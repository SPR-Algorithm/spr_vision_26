#ifndef TOOLS__LATENCY_PROFILER_HPP
#define TOOLS__LATENCY_PROFILER_HPP

#include <fmt/core.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "tools/logger.hpp"

namespace tools
{

class LatencyProfiler
{
public:
  using Clock = std::chrono::steady_clock;
  using TimePoint = Clock::time_point;

  static LatencyProfiler & instance()
  {
    static LatencyProfiler inst;
    return inst;
  }

  void record(const std::string & name, double ms)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto & vec = samples_[name];
    if (vec.size() >= kMaxSamplesPerMetric) {
      // 保留最新窗口，避免长时间测试内存无限增长
      vec.erase(vec.begin(), vec.begin() + static_cast<long>(kMaxSamplesPerMetric / 2));
    }
    vec.push_back(ms);
  }

  void record_since(const std::string & name, const TimePoint & start)
  {
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    record(name, ms);
  }

  void maybe_report(double interval_sec = 2.0)
  {
    std::map<std::string, std::vector<double>> snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto now = Clock::now();
      double elapsed = std::chrono::duration<double>(now - last_report_time_).count();
      if (elapsed < interval_sec || samples_.empty()) return;
      last_report_time_ = now;
      snapshot = samples_;
    }
    print_table(snapshot, "Realtime Latency Summary (ms)");
  }

  void dump_summary_and_csv(const std::string & output_dir = "logs")
  {
    std::map<std::string, std::vector<double>> snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (samples_.empty()) return;
      snapshot = samples_;
    }

    print_table(snapshot, "Final Latency Summary (ms)");

    try {
      std::filesystem::create_directories(output_dir);
      auto now_sys = std::chrono::system_clock::now();
      std::time_t now_c = std::chrono::system_clock::to_time_t(now_sys);
      std::tm tm_buf{};
      localtime_r(&now_c, &tm_buf);
      std::ostringstream oss;
      oss << output_dir << "/latency_summary_"
          << std::put_time(&tm_buf, "%Y%m%d_%H%M%S") << ".csv";
      std::string csv_path = oss.str();

      std::ofstream ofs(csv_path);
      if (ofs.is_open()) {
        ofs << "metric,count,mean_ms,p50_ms,p95_ms,p99_ms,min_ms,max_ms\n";
        for (const auto & [name, raw] : snapshot) {
          if (raw.empty()) continue;
          auto s = compute_stats(raw);
          ofs << name << "," << s.count << ","
              << std::fixed << std::setprecision(4)
              << s.mean << "," << s.p50 << "," << s.p95 << ","
              << s.p99 << "," << s.min_val << "," << s.max_val << "\n";
        }
        ofs.close();
        logger()->info("[LatencyProfiler] Saved CSV summary to {}", csv_path);
      }
    } catch (const std::exception & e) {
      logger()->warn("[LatencyProfiler] Failed to write CSV: {}", e.what());
    }
  }

private:
  struct Stats
  {
    size_t count = 0;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double min_val = 0.0;
    double max_val = 0.0;
  };

  static constexpr size_t kMaxSamplesPerMetric = 20000;

  LatencyProfiler() : last_report_time_(Clock::now()) {}

  static double percentile(const std::vector<double> & sorted, double p)
  {
    if (sorted.empty()) return 0.0;
    size_t idx = static_cast<size_t>(p * static_cast<double>(sorted.size() - 1));
    return sorted[std::min(idx, sorted.size() - 1)];
  }

  static Stats compute_stats(const std::vector<double> & raw)
  {
    Stats s;
    s.count = raw.size();
    std::vector<double> sorted = raw;
    std::sort(sorted.begin(), sorted.end());
    double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    s.mean = sum / static_cast<double>(sorted.size());
    s.p50 = percentile(sorted, 0.50);
    s.p95 = percentile(sorted, 0.95);
    s.p99 = percentile(sorted, 0.99);
    s.min_val = sorted.front();
    s.max_val = sorted.back();
    return s;
  }

  static void print_table(
    const std::map<std::string, std::vector<double>> & snapshot, const std::string & title)
  {
    std::string out = fmt::format(
      "\n==================== {} ====================\n"
      "{:<30} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}\n"
      "-------------------------------------------------------------------------------------------\n",
      title, "Metric", "Count", "Mean", "P50", "P95", "P99", "Min", "Max");
    for (const auto & [name, raw] : snapshot) {
      if (raw.empty()) continue;
      auto s = compute_stats(raw);
      out += fmt::format(
        "{:<30} {:>7} {:>8.3f} {:>8.3f} {:>8.3f} {:>8.3f} {:>8.3f} {:>8.3f}\n",
        name, s.count, s.mean, s.p50, s.p95, s.p99, s.min_val, s.max_val);
    }
    out += "===========================================================================================";
    logger()->info("{}", out);
  }

  std::mutex mutex_;
  std::map<std::string, std::vector<double>> samples_;
  TimePoint last_report_time_;
};

class ScopedLatencyTimer
{
public:
  explicit ScopedLatencyTimer(std::string name)
  : name_(std::move(name)), start_(LatencyProfiler::Clock::now())
  {
  }

  ~ScopedLatencyTimer() { LatencyProfiler::instance().record_since(name_, start_); }

private:
  std::string name_;
  LatencyProfiler::TimePoint start_;
};

}  // namespace tools

#endif  // TOOLS__LATENCY_PROFILER_HPP
