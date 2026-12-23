// One process-wide thread pool. The caller always takes part in its own loop, so nested loops and several
// concurrent documents cannot deadlock; they only share the same worker threads.
#pragma once
#include <functional>

namespace binnocr {

// Runs fn(i) for every i in [0, n) on at most `workers` threads, including the caller. Returns when all are done.
// The first exception thrown by fn is rethrown here.
void parallel_for(int n, int workers, const std::function<void(int)>& fn);

// Splits [0, total) into at most `workers` contiguous ranges and runs fn(begin, end) on each.
void parallel_ranges(int total, int workers, const std::function<void(int, int)>& fn);

}  // namespace binnocr
