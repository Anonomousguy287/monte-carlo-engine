#pragma once

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace montecarlo {

namespace detail {

template <typename FutureContainer>
void wait_for_all(FutureContainer& futures) {
    std::exception_ptr first_exception;

    for (auto& future : futures) {
        try {
            future.get();
        } catch (...) {
            if (!first_exception) {
                first_exception = std::current_exception();
            }
        }
    }

    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

} // namespace detail

struct ParallelOptions {
    // Zero selects the number of available hardware threads, with a minimum of one.
    std::size_t thread_count = 0;

    // Zero selects a chunk size based on the workload and worker count.
    std::size_t chunk_size = 0;

    // Master seed used by parallel random-number and simulation helpers.
    std::uint64_t seed = 0;
};

struct WorkRange {
    std::size_t begin = 0;
    std::size_t end = 0;

    std::size_t size() const noexcept {
        return end - begin;
    }

    bool empty() const noexcept {
        return begin == end;
    }
};

std::size_t default_thread_count() noexcept;
std::size_t resolve_thread_count(std::size_t requested);
std::vector<WorkRange> make_work_ranges(
    std::size_t item_count,
    std::size_t chunk_size
);
std::size_t automatic_chunk_size(
    std::size_t item_count,
    std::size_t thread_count
);

// SplitMix64-based seed derivation. A stream identifier always maps to the
// same derived seed, independently of thread scheduling.
std::uint64_t derive_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept;

class ThreadPool {
public:
    explicit ThreadPool(std::size_t thread_count = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    std::size_t thread_count() const noexcept;
    bool is_stopping() const noexcept;

    // Submit a nullary callable. Its return value or exception is delivered
    // through the returned future.
    template <typename Function>
    auto submit(Function&& function)
        -> std::future<typename std::invoke_result<Function>::type>
    {
        using Result = typename std::invoke_result<Function>::type;

        auto task = std::make_shared<std::packaged_task<Result()>>(
            std::forward<Function>(function)
        );
        std::future<Result> result = task->get_future();

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (stopping_) {
                throw std::runtime_error("Cannot submit a task to a stopping ThreadPool.");
            }

            tasks_.emplace_back([task]() {
                (*task)();
            });
        }

        condition_.notify_one();
        return result;
    }

    // Stop accepting tasks, finish queued tasks, and join all workers.
    void shutdown();

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> tasks_;
    mutable std::mutex queue_mutex_;
    std::condition_variable condition_;
    bool stopping_ = false;
};

template <typename Function>
void parallel_for(
    ThreadPool& pool,
    std::size_t item_count,
    Function&& function,
    std::size_t chunk_size = 0
) {
    if (item_count == 0) {
        return;
    }

    const std::size_t resolved_chunk = chunk_size == 0
        ? automatic_chunk_size(item_count, pool.thread_count())
        : chunk_size;

    const auto ranges = make_work_ranges(item_count, resolved_chunk);
    std::vector<std::future<void>> futures;
    futures.reserve(ranges.size());

    for (const WorkRange& range : ranges) {
        futures.emplace_back(pool.submit(
            [&function, range]() {
                for (std::size_t index = range.begin; index < range.end; ++index) {
                    function(index);
                }
            }
        ));
    }

    detail::wait_for_all(futures);
}

template <typename Function>
void parallel_for(
    std::size_t item_count,
    Function&& function,
    const ParallelOptions& options = {}
) {
    if (item_count == 0) {
        return;
    }

    ThreadPool pool(options.thread_count);
    parallel_for(pool, item_count, std::forward<Function>(function), options.chunk_size);
}

// Each chunk receives its own engine. The stream is tied to the chunk index,
// not the worker thread, so scheduling does not change the generated sequence.
template <typename Function>
void parallel_for_rng(
    ThreadPool& pool,
    std::size_t item_count,
    std::uint64_t master_seed,
    Function&& function,
    std::size_t chunk_size = 0
) {
    if (item_count == 0) {
        return;
    }

    const std::size_t resolved_chunk = chunk_size == 0
        ? automatic_chunk_size(item_count, pool.thread_count())
        : chunk_size;

    const auto ranges = make_work_ranges(item_count, resolved_chunk);
    std::vector<std::future<void>> futures;
    futures.reserve(ranges.size());

    for (std::size_t chunk_index = 0; chunk_index < ranges.size(); ++chunk_index) {
        const WorkRange range = ranges[chunk_index];
        futures.emplace_back(pool.submit(
            [&function, range, master_seed, chunk_index]() {
                std::mt19937_64 generator(
                    derive_seed(master_seed, static_cast<std::uint64_t>(chunk_index))
                );
                for (std::size_t index = range.begin; index < range.end; ++index) {
                    function(index, generator);
                }
            }
        ));
    }

    detail::wait_for_all(futures);
}

template <typename Function>
void parallel_for_rng(
    std::size_t item_count,
    std::uint64_t master_seed,
    Function&& function,
    const ParallelOptions& options = {}
) {
    if (item_count == 0) {
        return;
    }

    ThreadPool pool(options.thread_count);
    parallel_for_rng(
        pool,
        item_count,
        master_seed,
        std::forward<Function>(function),
        options.chunk_size
    );
}

// Execute one callable per contiguous batch. Each batch gets a distinct,
// deterministic random engine derived from its batch index.
template <typename Function>
void parallel_batches(
    ThreadPool& pool,
    std::size_t item_count,
    std::uint64_t master_seed,
    Function&& function,
    std::size_t chunk_size = 0
) {
    if (item_count == 0) {
        return;
    }

    const std::size_t resolved_chunk = chunk_size == 0
        ? automatic_chunk_size(item_count, pool.thread_count())
        : chunk_size;

    const auto ranges = make_work_ranges(item_count, resolved_chunk);
    std::vector<std::future<void>> futures;
    futures.reserve(ranges.size());

    for (std::size_t batch_index = 0; batch_index < ranges.size(); ++batch_index) {
        const WorkRange range = ranges[batch_index];
        futures.emplace_back(pool.submit(
            [&function, range, master_seed, batch_index]() {
                std::mt19937_64 generator(
                    derive_seed(master_seed, static_cast<std::uint64_t>(batch_index))
                );
                function(range.begin, range.end, generator);
            }
        ));
    }

    detail::wait_for_all(futures);
}

template <typename Function>
void parallel_batches(
    std::size_t item_count,
    std::uint64_t master_seed,
    Function&& function,
    const ParallelOptions& options = {}
) {
    if (item_count == 0) {
        return;
    }

    ThreadPool pool(options.thread_count);
    parallel_batches(
        pool,
        item_count,
        master_seed,
        std::forward<Function>(function),
        options.chunk_size
    );
}

template <typename Function>
auto parallel_map(
    std::size_t item_count,
    Function&& function,
    const ParallelOptions& options = {}
) -> std::vector<typename std::invoke_result<Function, std::size_t>::type>
{
    using Result = typename std::invoke_result<Function, std::size_t>::type;
    static_assert(!std::is_void<Result>::value, "parallel_map callable must return a value.");

    std::vector<std::optional<Result>> temporary(item_count);
    parallel_for(
        item_count,
        [&function, &temporary](std::size_t index) {
            temporary[index].emplace(function(index));
        },
        options
    );

    std::vector<Result> results;
    results.reserve(item_count);
    for (auto& value : temporary) {
        results.emplace_back(std::move(value.value()));
    }
    return results;
}

// Parallel reduction over independent chunks. The final combination is
// performed in chunk order, making the reduction order deterministic for a
// fixed chunk size. Floating-point results may differ from serial summation.
template <typename Value, typename MapFunction, typename CombineFunction>
Value parallel_reduce(
    std::size_t item_count,
    Value initial_value,
    MapFunction&& map_function,
    CombineFunction&& combine_function,
    const ParallelOptions& options = {}
) {
    if (item_count == 0) {
        return initial_value;
    }

    const std::size_t thread_count = resolve_thread_count(options.thread_count);
    const std::size_t chunk_size = options.chunk_size == 0
        ? automatic_chunk_size(item_count, thread_count)
        : options.chunk_size;
    const auto ranges = make_work_ranges(item_count, chunk_size);

    std::vector<std::optional<Value>> partials(ranges.size());
    parallel_for(
        ranges.size(),
        [&ranges, &partials, &map_function, &combine_function](std::size_t chunk_index) {
            Value partial{};
            const WorkRange range = ranges[chunk_index];
            for (std::size_t index = range.begin; index < range.end; ++index) {
                partial = combine_function(
                    std::move(partial),
                    map_function(index)
                );
            }
            partials[chunk_index].emplace(std::move(partial));
        },
        options
    );

    for (auto& partial : partials) {
        initial_value = combine_function(
            std::move(initial_value),
            std::move(partial.value())
        );
    }
    return initial_value;
}

std::vector<double> parallel_uniform_samples(
    std::size_t count,
    std::uint64_t seed,
    const ParallelOptions& options = {}
);

std::vector<double> parallel_normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed,
    const ParallelOptions& options = {}
);

// Generic parallel sampling for standard-library-style distributions whose
// call operator accepts an mt19937_64 engine. Each chunk owns a distribution
// copy, avoiding shared mutable distribution state between worker threads.
template <typename Distribution>
auto parallel_sample_distribution(
    std::size_t count,
    Distribution distribution,
    std::uint64_t seed,
    const ParallelOptions& options = {}
) -> std::vector<decltype(distribution(std::declval<std::mt19937_64&>()))>
{
    using Sample = decltype(distribution(std::declval<std::mt19937_64&>()));
    std::vector<Sample> samples(count);

    parallel_batches(
        count,
        seed,
        [&samples, distribution](
            std::size_t begin,
            std::size_t end,
            std::mt19937_64& generator
        ) mutable {
            auto local_distribution = distribution;
            for (std::size_t index = begin; index < end; ++index) {
                samples[index] = local_distribution(generator);
            }
        },
        options
    );

    return samples;
}

double parallel_estimate_mean(
    const std::vector<double>& values,
    const ParallelOptions& options = {}
);

double parallel_estimate_pi(
    std::size_t sample_count,
    std::uint64_t seed,
    const ParallelOptions& options = {}
);

} // namespace montecarlo
