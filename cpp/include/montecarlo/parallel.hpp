#pragma once

/**
 * @file parallel.hpp
 * @brief Thread-pool and parallel execution utilities.
 *
 * Provides work partitioning, parallel loops, batches, maps, reductions,
 * random-number-aware execution, and higher-level parallel sampling helpers.
 * Callables passed to parallel operations may run concurrently and must
 * handle shared state safely.
 */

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

// Wait for every submitted task, even if one or more tasks fail.
// Rethrow the first exception after all tasks have finished.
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

// Safely submit a group of tasks and wait for them.
// If submission fails partway through, wait for already-submitted tasks
// before rethrowing the original submission exception.
template <typename SubmissionFunction>
void submit_and_wait(
    std::vector<std::future<void>>& futures,
    SubmissionFunction&& submission
) {
    try {
        submission();
    } catch (...) {
        const std::exception_ptr submission_error =
            std::current_exception();

        try {
            wait_for_all(futures);
        } catch (...) {
            // Preserve the original submission exception.
        }

        std::rethrow_exception(submission_error);
    }

    wait_for_all(futures);
}

}

// Configuration and work ranges

/// Controls worker count, work chunking, and random seed for parallel helpers.
struct ParallelOptions {
    // Zero selects the available hardware thread count, with a minimum of one.
    std::size_t thread_count = 0;

    // Zero selects a chunk size automatically.
    std::size_t chunk_size = 0;

    // Master seed used by parallel random-number and simulation helpers.
    std::uint64_t seed = 0;
};

/// Half-open interval [begin, end) assigned to one unit of work.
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

// SplitMix64-based seed derivation.
// A stream identifier always maps to the same derived seed,
// independently of thread scheduling.
std::uint64_t derive_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept;

// Thread pool

/// Fixed-size worker pool that executes submitted tasks and returns futures.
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

    // Submit a nullary callable.
    // Its return value or exception is delivered through the future.
    template <typename Function>
    auto submit(Function&& function)
        -> std::future<typename std::invoke_result<Function>::type>
    {
        using Result =
            typename std::invoke_result<Function>::type;

        auto task =
            std::make_shared<std::packaged_task<Result()>>(
                std::forward<Function>(function)
            );

        std::future<Result> result = task->get_future();

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);

            if (stopping_) {
                throw std::runtime_error(
                    "Cannot submit a task to a stopping ThreadPool."
                );
            }

            tasks_.emplace_back([task]() {
                (*task)();
            });
        }

        condition_.notify_one();

        return result;
    }

    // Stop accepting new tasks, finish queued tasks, and join workers.
    void shutdown();

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> tasks_;

    mutable std::mutex queue_mutex_;
    std::condition_variable condition_;

    bool stopping_ = false;
};

// Parallel for

// Execute a function once for every index.
// The supplied function may be called concurrently, so it must be
// thread-safe when it accesses shared state.
/// Execute an index-based callable over the range [0, item_count).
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

    const std::size_t resolved_chunk =
        chunk_size == 0
            ? automatic_chunk_size(item_count, pool.thread_count())
            : chunk_size;

    const auto ranges =
        make_work_ranges(item_count, resolved_chunk);

    std::vector<std::future<void>> futures;
    futures.reserve(ranges.size());

    detail::submit_and_wait(futures, [&]() {
        for (const WorkRange& range : ranges) {
            futures.emplace_back(pool.submit(
                [&function, range]() {
                    for (std::size_t index = range.begin;
                         index < range.end;
                         ++index) {
                        function(index);
                    }
                }
            ));
        }
    });
}

// Convenience overload that creates and manages its own thread pool.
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

    parallel_for(
        pool,
        item_count,
        std::forward<Function>(function),
        options.chunk_size
    );
}

// -----------------------------------------------------------------------------
// Parallel for with random-number generation
// -----------------------------------------------------------------------------

// Each chunk receives its own random engine.
// Streams are tied to chunk indices rather than worker threads.
// Therefore, scheduling does not change the generated sequence.
/// Execute index-based work with a deterministic random engine per chunk.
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

    const std::size_t resolved_chunk =
        chunk_size == 0
            ? automatic_chunk_size(item_count, pool.thread_count())
            : chunk_size;

    const auto ranges =
        make_work_ranges(item_count, resolved_chunk);

    std::vector<std::future<void>> futures;
    futures.reserve(ranges.size());

    detail::submit_and_wait(futures, [&]() {
        for (std::size_t chunk_index = 0;
             chunk_index < ranges.size();
             ++chunk_index) {
            const WorkRange range = ranges[chunk_index];

            futures.emplace_back(pool.submit(
                [&function, range, master_seed, chunk_index]() {
                    std::mt19937_64 generator(
                        derive_seed(
                            master_seed,
                            static_cast<std::uint64_t>(chunk_index)
                        )
                    );

                    for (std::size_t index = range.begin;
                         index < range.end;
                         ++index) {
                        function(index, generator);
                    }
                }
            ));
        }
    });
}

// Convenience overload that creates its own thread pool.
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

// -----------------------------------------------------------------------------
// Parallel batches
// -----------------------------------------------------------------------------

// Execute one function per contiguous batch.
// Each batch receives a distinct deterministic random engine.
// The supplied function may be called concurrently.
/// Execute one callable per contiguous chunk, with a chunk-specific RNG.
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

    const std::size_t resolved_chunk =
        chunk_size == 0
            ? automatic_chunk_size(item_count, pool.thread_count())
            : chunk_size;

    const auto ranges =
        make_work_ranges(item_count, resolved_chunk);

    std::vector<std::future<void>> futures;
    futures.reserve(ranges.size());

    detail::submit_and_wait(futures, [&]() {
        for (std::size_t batch_index = 0;
             batch_index < ranges.size();
             ++batch_index) {
            const WorkRange range = ranges[batch_index];

            futures.emplace_back(pool.submit(
                [&function, range, master_seed, batch_index]() {
                    std::mt19937_64 generator(
                        derive_seed(
                            master_seed,
                            static_cast<std::uint64_t>(batch_index)
                        )
                    );

                    function(
                        range.begin,
                        range.end,
                        generator
                    );
                }
            ));
        }
    });
}

// Convenience overload that creates its own thread pool.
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

// -----------------------------------------------------------------------------
// Parallel map
// -----------------------------------------------------------------------------

// Apply a function to every index and return results in input-index order.
// The supplied function may be called concurrently.
/// Map indices in parallel and return results in original index order.
template <typename Function>
auto parallel_map(
    std::size_t item_count,
    Function&& function,
    const ParallelOptions& options = {}
) -> std::vector<
    typename std::invoke_result<Function, std::size_t>::type
> {
    using Result =
        typename std::invoke_result<Function, std::size_t>::type;

    static_assert(
        !std::is_void<Result>::value,
        "parallel_map callable must return a value."
    );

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

// -----------------------------------------------------------------------------
// Parallel reduction
// -----------------------------------------------------------------------------

// Reduce values across independent chunks.
//
// Partial results are combined in chunk order, making the reduction order
// deterministic for a fixed chunk size.
//
// Floating-point results may differ from serial summation because the
// grouping of additions is different.
//
// MapFunction and CombineFunction may be called concurrently while
// processing chunks. They must be safe for concurrent invocation.
template <
    typename Value,
    typename MapFunction,
    typename CombineFunction
>
/// Reduce chunk-local results, combining partials in chunk order.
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

    const std::size_t thread_count =
        resolve_thread_count(options.thread_count);

    const std::size_t chunk_size =
        options.chunk_size == 0
            ? automatic_chunk_size(item_count, thread_count)
            : options.chunk_size;

    const auto ranges =
        make_work_ranges(item_count, chunk_size);

    std::vector<std::optional<Value>> partials(ranges.size());

    parallel_for(
        ranges.size(),
        [&ranges,
         &partials,
         &map_function,
         &combine_function](std::size_t chunk_index) {
            Value partial{};

            const WorkRange range = ranges[chunk_index];

            for (std::size_t index = range.begin;
                 index < range.end;
                 ++index) {
                partial = combine_function(
                    std::move(partial),
                    map_function(index)
                );
            }

            partials[chunk_index].emplace(
                std::move(partial)
            );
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

// -----------------------------------------------------------------------------
// Parallel sampling and estimators
// -----------------------------------------------------------------------------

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

// Generic parallel sampling for standard-library-style distributions.
//
// Each batch receives its own distribution copy and random engine,
// avoiding shared mutable distribution state between workers.
template <typename Distribution>
auto parallel_sample_distribution(
    std::size_t count,
    Distribution distribution,
    std::uint64_t seed,
    const ParallelOptions& options = {}
) -> std::vector<
    decltype(distribution(std::declval<std::mt19937_64&>()))
> {
    using Sample =
        decltype(distribution(std::declval<std::mt19937_64&>()));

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

            for (std::size_t index = begin;
                 index < end;
                 ++index) {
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
