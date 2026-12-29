/**
 * @file parallel.hpp
 * @brief Thread-pool and parallel execution utilities.
 *
 * Provides work partitioning, parallel loops, random-number-aware execution,
 * parallel batches, maps, reductions, sampling, and parallel estimators.
 *
 * Callables supplied to parallel operations may execute concurrently. They
 * must be safe for concurrent invocation when they access shared state.
 *
 * Random engines are derived from a master seed and a stream identifier.
 * For chunk-based operations, streams are associated with chunk indices
 * rather than worker threads, so scheduling does not change which stream is
 * assigned to a given chunk.
 */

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

/**
 * @brief Wait for all submitted tasks and rethrow the first task exception.
 *
 * Every future is retrieved, even if an earlier future throws. This ensures
 * that all submitted tasks have completed before an exception is propagated.
 *
 * @tparam FutureContainer Container of futures supporting iteration and
 *                         `get()` on each element.
 * @param futures Futures representing submitted tasks.
 *
 * @throws Any exception stored in a future. The first exception encountered
 *         during iteration is rethrown after all futures have been retrieved.
 */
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

/**
 * @brief Submit a group of tasks and wait for all successfully submitted tasks.
 *
 * If task submission fails partway through, this function waits for tasks
 * already submitted before rethrowing the original submission exception.
 * Exceptions raised while waiting in that failure path do not replace the
 * original submission exception.
 *
 * @tparam SubmissionFunction Callable that submits tasks and appends their
 *                             futures to `futures`.
 * @param futures Futures for submitted tasks.
 * @param submission Callable that performs task submission.
 *
 * @throws The original submission exception if submission fails.
 * @throws The first task exception if submission succeeds but a task fails.
 */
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

/**
 * @brief Configuration for parallel execution helpers.
 *
 * A zero thread count selects the hardware concurrency reported by the
 * standard library, with a minimum of one worker. A zero chunk size requests
 * automatic work partitioning.
 */
struct ParallelOptions {
    /**
     * @brief Requested worker count.
     *
     * A value of zero selects `default_thread_count()`.
     */
    std::size_t thread_count = 0;

    /**
     * @brief Number of items assigned to each chunk.
     *
     * A value of zero selects an automatically calculated chunk size.
     */
    std::size_t chunk_size = 0;

    /**
     * @brief Master seed used by parallel random-number helpers.
     *
     * Individual random streams are derived from this seed and their
     * corresponding stream identifiers.
     */
    std::uint64_t seed = 0;
};

/**
 * @brief Half-open range of work indices.
 *
 * Represents the interval [begin, end). The range includes `begin` and
 * excludes `end`.
 */
struct WorkRange {
    /// Inclusive beginning index.
    std::size_t begin = 0;

    /// Exclusive ending index.
    std::size_t end = 0;

    /**
     * @brief Return the number of indices in the range.
     * @return `end - begin`.
     */
    std::size_t size() const noexcept {
        return end - begin;
    }

    /**
     * @brief Check whether the range contains no indices.
     * @return True when `begin == end`.
     */
    bool empty() const noexcept {
        return begin == end;
    }
};

/**
 * @brief Return the hardware concurrency reported by the standard library.
 *
 * If the hardware concurrency value is unavailable or reported as zero,
 * this function returns one.
 *
 * @return A thread count of at least one.
 */
std::size_t default_thread_count() noexcept;

/**
 * @brief Resolve a requested thread count.
 *
 * A requested value of zero is replaced with `default_thread_count()`.
 * Nonzero values are returned unchanged.
 *
 * @param requested Requested worker count.
 * @return Resolved worker count, guaranteed to be at least one.
 */
std::size_t resolve_thread_count(std::size_t requested);

/**
 * @brief Partition an item range into contiguous work ranges.
 *
 * Produces half-open ranges that cover [0, item_count) without gaps or
 * overlaps. All ranges have at most `chunk_size` items; the final range may
 * be shorter.
 *
 * An item count of zero produces an empty result.
 *
 * @param item_count Total number of items to partition.
 * @param chunk_size Maximum number of items in each range.
 * @return Contiguous work ranges in ascending index order.
 *
 * @throws std::invalid_argument if `chunk_size` is zero.
 * @throws std::length_error if the required number of ranges exceeds the
 *         maximum supported vector size.
 */
std::vector<WorkRange> make_work_ranges(
    std::size_t item_count,
    std::size_t chunk_size
);

/**
 * @brief Calculate an automatic chunk size for parallel work.
 *
 * The calculation aims to create approximately four chunks per worker,
 * subject to integer limits. The returned chunk size is always at least one.
 * An item count of zero returns one.
 *
 * @param item_count Number of items to partition.
 * @param thread_count Number of workers to account for.
 * @return Automatically selected chunk size.
 */
std::size_t automatic_chunk_size(
    std::size_t item_count,
    std::size_t thread_count
);

/**
 * @brief Derive a deterministic random seed for an independent stream.
 *
 * Uses a SplitMix64-style mixing sequence to derive a seed from a master seed
 * and stream identifier. The same pair of inputs always produces the same
 * output, independently of thread scheduling.
 *
 * @param master_seed Master seed for the parallel operation.
 * @param stream_id Identifier of the random stream.
 * @return Derived 64-bit seed.
 */
std::uint64_t derive_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept;

/**
 * @brief Fixed-size worker pool for executing submitted tasks.
 *
 * The pool owns a fixed set of worker threads and a shared task queue.
 * Submitted callables are executed by available workers, and their return
 * values or exceptions are delivered through the futures returned by
 * `submit()`.
 *
 * Calling `shutdown()` stops acceptance of new tasks, allows queued tasks to
 * finish, and joins the worker threads. Destruction also shuts down the pool.
 *
 * The pool is neither copyable nor movable.
 */
class ThreadPool {
public:
    /**
     * @brief Construct a thread pool.
     *
     * A thread count of zero is resolved using `default_thread_count()`.
     *
     * @param thread_count Requested number of worker threads.
     *
     * @throws Any exception raised while creating worker threads. If
     *         construction fails partway through, already-created workers
     *         are shut down before the exception is rethrown.
     */
    explicit ThreadPool(std::size_t thread_count = 0);

    /**
     * @brief Shut down the pool and join its worker threads.
     */
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    /**
     * @brief Return the number of worker threads owned by the pool.
     * @return Number of worker threads.
     */
    std::size_t thread_count() const noexcept;

    /**
     * @brief Check whether the pool has entered its stopping state.
     * @return True if shutdown has begun.
     */
    bool is_stopping() const noexcept;

    /**
     * @brief Submit a nullary callable for execution.
     *
     * The callable is placed in the task queue and executed by a worker.
     * Its return value or exception is made available through the returned
     * future.
     *
     * @tparam Function Callable type.
     * @param function Callable to execute.
     * @return Future containing the callable's result.
     *
     * @throws std::runtime_error if the pool is stopping and cannot accept
     *         another task.
     * @throws Any exception raised while constructing or queueing the task.
     */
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

    /**
     * @brief Stop accepting tasks, finish queued work, and join workers.
     *
     * Repeated calls after shutdown has started return without initiating
     * another shutdown sequence.
     */
    void shutdown();

private:
    /// Worker-thread entry point.
    void worker_loop();

    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> tasks_;

    mutable std::mutex queue_mutex_;
    std::condition_variable condition_;

    bool stopping_ = false;
};

/**
 * @brief Execute an index-based callable over [0, item_count).
 *
 * Work is divided into contiguous chunks and submitted to the supplied pool.
 * The function waits for all submitted chunks to finish before returning.
 *
 * The callable may be invoked concurrently by multiple workers. It must
 * therefore be safe for concurrent invocation when it accesses shared state.
 *
 * @tparam Function Callable accepting one `std::size_t` index.
 * @param pool Thread pool used to execute the work.
 * @param item_count Number of indices to process.
 * @param function Callable invoked once for each index.
 * @param chunk_size Number of indices per chunk; zero selects an automatic
 *                   chunk size based on the pool's worker count.
 *
 * @throws std::invalid_argument if a nonzero item count is supplied with an
 *         invalid chunk size.
 * @throws Any exception raised during task submission or by the callable.
 *
 * @note An item count of zero returns immediately without submitting tasks.
 */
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

/**
 * @brief Execute an index-based callable using a locally managed thread pool.
 *
 * This overload constructs a pool using `options.thread_count` and delegates
 * execution to the pool-based overload.
 *
 * @tparam Function Callable accepting one `std::size_t` index.
 * @param item_count Number of indices to process.
 * @param function Callable invoked once for each index.
 * @param options Parallel execution configuration.
 *
 * @throws Any exception propagated by the pool-based overload or raised
 *         during pool construction.
 */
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

/**
 * @brief Execute index-based work with a deterministic random engine per chunk.
 *
 * Each chunk receives a separate `std::mt19937_64` engine. Its seed is derived
 * from `master_seed` and the chunk index, not the worker thread that happens
 * to execute it.
 *
 * The callable is invoked as `function(index, generator)` for every index.
 * It may be called concurrently and must be safe for concurrent invocation.
 *
 * @tparam Function Callable accepting an index and a random engine reference.
 * @param pool Thread pool used to execute the work.
 * @param item_count Number of indices to process.
 * @param master_seed Master seed used to derive chunk-specific streams.
 * @param function Callable invoked for each index and its chunk's engine.
 * @param chunk_size Number of indices per chunk; zero selects an automatic
 *                   chunk size.
 *
 * @throws Any exception raised during partitioning, task submission, or
 *         callable execution.
 *
 * @note A fixed seed and fixed chunk size produce the same chunk-to-stream
 *       assignment independently of worker scheduling.
 */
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

/**
 * @brief Execute random-number-aware work using a locally managed pool.
 *
 * Constructs a thread pool from `options.thread_count` and delegates to the
 * pool-based `parallel_for_rng` overload.
 *
 * @tparam Function Callable accepting an index and random engine reference.
 * @param item_count Number of indices to process.
 * @param master_seed Master seed used to derive chunk-specific streams.
 * @param function Callable invoked for each index.
 * @param options Parallel execution configuration.
 *
 * @throws Any exception propagated by the pool-based overload or raised
 *         during pool construction.
 */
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

/**
 * @brief Execute one callable per contiguous chunk, with a chunk-specific RNG.
 *
 * Each invocation receives the half-open index range for one chunk and a
 * dedicated random engine:
 *
 * `function(begin, end, generator)`
 *
 * Chunk engines are seeded from `master_seed` and the chunk index. The
 * callable may execute concurrently across chunks and must be safe for
 * concurrent invocation.
 *
 * @tparam Function Callable accepting begin index, end index, and engine
 *                  reference.
 * @param pool Thread pool used to execute the batches.
 * @param item_count Number of items to partition.
 * @param master_seed Master seed used to derive chunk-specific streams.
 * @param function Callable invoked once for each chunk.
 * @param chunk_size Number of items per chunk; zero selects an automatic
 *                   chunk size.
 *
 * @throws Any exception raised during partitioning, submission, or callable
 *         execution.
 *
 * @note An item count of zero returns without submitting tasks.
 */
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

/**
 * @brief Execute batches using a locally managed thread pool.
 *
 * Constructs a pool from `options.thread_count` and delegates to the
 * pool-based `parallel_batches` overload.
 *
 * @tparam Function Callable accepting begin index, end index, and engine
 *                  reference.
 * @param item_count Number of items to partition.
 * @param master_seed Master seed used to derive chunk-specific streams.
 * @param function Callable invoked once per chunk.
 * @param options Parallel execution configuration.
 *
 * @throws Any exception propagated by the pool-based overload or raised
 *         during pool construction.
 */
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

/**
 * @brief Map an index-based callable over a range in parallel.
 *
 * Invokes the callable once for each index in [0, item_count) and returns
 * the results in their original index order, regardless of task completion
 * order.
 *
 * The callable may be invoked concurrently and must be safe for concurrent
 * invocation.
 *
 * @tparam Function Callable accepting one `std::size_t` index.
 * @param item_count Number of indices to process.
 * @param function Callable whose result is stored for each index.
 * @param options Parallel execution configuration.
 * @return Vector of callable results in ascending input-index order.
 *
 * @throws Any exception raised by the callable or parallel execution.
 *
 * @note The callable must return a non-void value. This requirement is
 *       enforced at compile time.
 */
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

/**
 * @brief Reduce values across independent chunks.
 *
 * Each chunk accumulates a partial result by repeatedly applying
 * `combine_function` to the current partial and the value returned by
 * `map_function(index)`.
 *
 * Partial results are then combined into `initial_value` in chunk order.
 * This makes the reduction order deterministic for a fixed chunk size,
 * although floating-point results may differ from serial accumulation
 * because additions are grouped differently.
 *
 * The map and combine callables may be invoked concurrently while chunks
 * are processed. They must be safe for concurrent invocation.
 *
 * @tparam Value Type used for partial and final results.
 * @tparam MapFunction Callable mapping an index to a value.
 * @tparam CombineFunction Callable combining two values.
 * @param item_count Number of indices to process.
 * @param initial_value Initial value used when combining chunk partials.
 * @param map_function Callable evaluated once for each index.
 * @param combine_function Callable used to accumulate values and combine
 *                         partial results.
 * @param options Parallel execution configuration.
 * @return Reduced result. If `item_count` is zero, returns `initial_value`.
 *
 * @throws Any exception raised by either callable or parallel execution.
 *
 * @note The value type must be default-constructible because each chunk
 *       starts with a default-initialised partial value.
 */
template <
    typename Value,
    typename MapFunction,
    typename CombineFunction
>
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

/**
 * @brief Generate parallel samples from a uniform distribution on [0, 1).
 *
 * Samples are generated in independent chunks using random engines derived
 * from `seed` and chunk indices.
 *
 * @param count Number of samples to generate.
 * @param seed Master random seed.
 * @param options Parallel execution configuration.
 * @return Vector containing `count` uniform samples.
 *
 * @throws std::length_error if `count` exceeds the maximum supported vector
 *         size.
 * @throws Any exception raised during allocation or parallel execution.
 *
 * @note A count of zero returns an empty vector.
 */
std::vector<double> parallel_uniform_samples(
    std::size_t count,
    std::uint64_t seed,
    const ParallelOptions& options = {}
);

/**
 * @brief Generate parallel samples from a normal distribution.
 *
 * Uses independent random engines for separate chunks. The standard
 * deviation must be finite and non-negative. A zero standard deviation
 * produces a vector containing the mean without constructing a normal
 * distribution object.
 *
 * @param count Number of samples to generate.
 * @param mean Distribution mean.
 * @param standard_deviation Distribution standard deviation.
 * @param seed Master random seed.
 * @param options Parallel execution configuration.
 * @return Vector containing the generated samples.
 *
 * @throws std::invalid_argument if the mean is non-finite, or if the standard
 *         deviation is non-finite or negative.
 * @throws std::length_error if `count` exceeds the maximum supported vector
 *         size.
 * @throws Any exception raised during allocation or parallel execution.
 */
std::vector<double> parallel_normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed,
    const ParallelOptions& options = {}
);

/**
 * @brief Generate samples using a standard-library-style distribution.
 *
 * A copy of the supplied distribution is made for each batch, so workers do
 * not share mutable distribution state. Each batch also receives its own
 * random engine derived from the master seed and batch index.
 *
 * The distribution must be callable with a `std::mt19937_64` engine
 * reference. Its return type determines the element type of the result.
 *
 * @tparam Distribution Distribution callable accepting an engine reference.
 * @param count Number of samples to generate.
 * @param distribution Distribution object to copy for each batch.
 * @param seed Master random seed.
 * @param options Parallel execution configuration.
 * @return Vector of generated samples in index order.
 *
 * @throws Any exception raised by distribution invocation, copying the
 *         distribution, allocation, or parallel execution.
 *
 * @note The distribution object is passed by value. The implementation
 *       creates a local copy for each batch.
 */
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

/**
 * @brief Estimate the arithmetic mean using parallel reduction.
 *
 * Every input value must be finite. Accumulation is performed using
 * `long double`, and the final result must be representable as a finite
 * `double`.
 *
 * @param values Non-empty input values.
 * @param options Parallel execution configuration.
 * @return Estimated arithmetic mean.
 *
 * @throws std::invalid_argument if `values` is empty or contains a
 *         non-finite value.
 * @throws std::overflow_error if the calculated mean cannot be represented
 *         as a finite `double`.
 * @throws Any exception raised during parallel execution.
 */
double parallel_estimate_mean(
    const std::vector<double>& values,
    const ParallelOptions& options = {}
);

double parallel_estimate_mean(
    const double* values,
    std::size_t size,
    const ParallelOptions& options = {}
);

/**
 * @brief Estimate pi using parallel Monte Carlo sampling.
 *
 * Samples points uniformly from the unit square and counts the proportion
 * that lie inside the quarter unit circle. The estimate is four times the
 * fraction of points inside the circle.
 *
 * Each work chunk receives an independent random engine derived from the
 * supplied seed and its chunk index.
 *
 * @param sample_count Number of random points to generate.
 * @param seed Master random seed.
 * @param options Parallel execution configuration.
 * @return Monte Carlo estimate of pi.
 *
 * @throws std::invalid_argument if `sample_count` is zero.
 * @throws Any exception raised during work partitioning or parallel
 *         execution.
 */
double parallel_estimate_pi(
    std::size_t sample_count,
    std::uint64_t seed,
    const ParallelOptions& options = {}
);

} // namespace montecarlo