#include "core/parallel.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace binnocr {
namespace {

class Pool {
public:
    static Pool& get() {
        static Pool pool;
        return pool;
    }
    void submit(int copies, const std::function<void()>& task) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int i = 0; i < copies; ++i) queue_.push_back(task);
        }
        copies == 1 ? cv_.notify_one() : cv_.notify_all();
    }

private:
    Pool() {
        const unsigned n = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < n; ++i) threads_.emplace_back([this] { work(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }
    void work() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> threads_;
    bool stop_ = false;
};

struct Loop {
    int n = 0;
    const std::function<void(int)>* fn = nullptr;  // valid while finished < n: the caller waits for that
    std::atomic<int> next{0};
    std::mutex mu;
    std::condition_variable cv;
    int finished = 0;
    std::exception_ptr error;

    void run() {
        for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) {
            std::exception_ptr e;
            try {
                (*fn)(i);
            } catch (...) {
                e = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(mu);
            if (e && !error) error = e;
            if (++finished == n) cv.notify_all();
        }
    }
};

}  // namespace

void parallel_for(int n, int workers, const std::function<void(int)>& fn) {
    workers = std::min(workers, n);
    if (workers <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    // Shared ownership: a helper that is scheduled late finds no index left and must still be able to look.
    auto loop = std::make_shared<Loop>();
    loop->n = n;
    loop->fn = &fn;
    Pool::get().submit(workers - 1, [loop] { loop->run(); });
    loop->run();
    std::unique_lock<std::mutex> lock(loop->mu);
    loop->cv.wait(lock, [&] { return loop->finished == n; });
    if (loop->error) std::rethrow_exception(loop->error);
}

void parallel_ranges(int total, int workers, const std::function<void(int, int)>& fn) {
    const int nw = std::min(std::max(1, workers), total);
    parallel_for(nw, nw, [&](int t) {
        fn(static_cast<int>(static_cast<long long>(t) * total / nw),
           static_cast<int>(static_cast<long long>(t + 1) * total / nw));
    });
}

}  // namespace binnocr
