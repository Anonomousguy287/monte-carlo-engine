/**
 * @file parallel.cpp
 * @brief Thread-pool execution, work partitioning, parallel sampling, and parallel estimators.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace montecarlo {

namespace {

void validate_sample_count(
    std::size_t count,
    const std::vector<double>& container,
    const char* name
) {
    if (count > container.max_size()) {
        throw std::length_error(
            std::string(name) + " exceeds the maximum supported vector size."
        );
    }
}

} // namespace

std::size_t default_thread_count() noexcept {
    const unsigned int available = std::thread::hardware_concurrency();

    return available == 0
        ? 1U
        : static_cast<std::size_t>(available);
}

std::size_t resolve_thread_count(std::size_t requested) {
    return requested == 0
        ? default_thread_count()
        : requested;
}

std::vector<WorkRange> make_work_ranges(
    std::size_t item_count,
    std::size_t chunk_size
) {
    if (chunk_size == 0) {
        throw std::invalid_argument(
            "chunk_size must be greater than zero."
        );
    }

    std::vector<WorkRange> ranges;

    if (item_count == 0) {
        return ranges;
    }

    const std::size_t number_of_chunks =
        item_count / chunk_size
        + (item_count % chunk_size != 0 ? 1U : 0U);

    if (number_of_chunks > ranges.max_size()) {
        throw std::length_error(
            "The requested number of work ranges is too large."
        );
    }

    ranges.reserve(number_of_chunks);

    for (std::size_t begin = 0; begin < item_count;) {
        const std::size_t remaining = item_count - begin;
        const std::size_t length = std::min(chunk_size, remaining);
        const std::size_t end = begin + length;

        ranges.push_back({begin, end});
        begin = end;
    }

    return ranges;
}

std::size_t automatic_chunk_size(
    std::size_t item_count,
    std::size_t thread_count
) {
    if (item_count == 0) {
        return 1;
    }

    const std::size_t workers =
        std::max<std::size_t>(1, thread_count);

    const std::size_t maximum =
        std::numeric_limits<std::size_t>::max();

    const std::size_t desired_chunks =
        workers > maximum / 4
            ? workers
            : workers * 4;

    return std::max<std::size_t>(
        1,
        item_count / desired_chunks
            + (item_count % desired_chunks != 0 ? 1U : 0U)
    );
}

std::uint64_t derive_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept {
    std::uint64_t value =
        master_seed
        + 0x9E3779B97F4A7C15ULL * (stream_id + 1ULL);

    value = (value ^ (value >> 30U))
        * 0xBF58476D1CE4E5B9ULL;

    value = (value ^ (value >> 27U))
        * 0x94D049BB133111EBULL;

    return value ^ (value >> 31U);
}
// Thread pool
ThreadPool::ThreadPool(std::size_t thread_count) {
    const std::size_t resolved_count =
        resolve_thread_count(thread_count);

    workers_.reserve(resolved_count);

    try {
        for (std::size_t index = 0; index < resolved_count; ++index) {
            workers_.emplace_back([this]() {
                worker_loop();
            });
        }
    } catch (...) {
        shutdown();
        throw;
    }
}

ThreadPool::~ThreadPool() {
    shutdown();
}

std::size_t ThreadPool::thread_count() const noexcept {
    return workers_.size();
}

bool ThreadPool::is_stopping() const noexcept {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    return stopping_;
}

void ThreadPool::shutdown() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);

        if (stopping_) {
            return;
        }

        stopping_ = true;
    }

    condition_.notify_all();

    for (std::thread& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }

    workers_.clear();
}

void ThreadPool::worker_loop() {
    while (true) {
        std::function<void()> task;

        {
            std::unique_lock<std::mutex> lock(queue_mutex_);

            condition_.wait(lock, [this]() {
                return stopping_ || !tasks_.empty();
            });

            if (stopping_ && tasks_.empty()) {
                return;
            }

            task = std::move(tasks_.front());
            tasks_.pop_front();
        }

        task();
    }
}
// Parallel random sampling
std::vector<double> parallel_uniform_samples(
    std::size_t count,
    std::uint64_t seed,
    const ParallelOptions& options
) {
    std::vector<double> values;
    validate_sample_count(count, values, "count");

    values.resize(count);

    if (count == 0) {
        return values;
    }

    parallel_batches(
        count,
        seed,
        [&values](
            std::size_t begin,
            std::size_t end,
            std::mt19937_64& generator
        ) {
            std::uniform_real_distribution<double> distribution(
                0.0,
                1.0
            );

            for (std::size_t index = begin; index < end; ++index) {
                values[index] = distribution(generator);
            }
        },
        options
    );

    return values;
}

std::vector<double> parallel_normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed,
    const ParallelOptions& options
) {
    if (!std::isfinite(mean)) {
        throw std::invalid_argument(
            "mean must be finite."
        );
    }

    if (!std::isfinite(standard_deviation)
        || standard_deviation < 0.0) {
        throw std::invalid_argument(
            "standard_deviation must be finite and non-negative."
        );
    }

    std::vector<double> values;
    validate_sample_count(count, values, "count");

    // A zero standard deviation produces the constant value mean.
    // Avoid constructing normal_distribution with a zero deviation.
    if (standard_deviation == 0.0) {
        return std::vector<double>(count, mean);
    }

    values.resize(count);

    if (count == 0) {
        return values;
    }

    parallel_batches(
        count,
        seed,
        [&values, mean, standard_deviation](
            std::size_t begin,
            std::size_t end,
            std::mt19937_64& generator
        ) {
            // One distribution object per batch, not one per sample.
            std::normal_distribution<double> distribution(
                mean,
                standard_deviation
            );

            for (std::size_t index = begin; index < end; ++index) {
                values[index] = distribution(generator);
            }
        },
        options
    );

    return values;
}
// Parallel estimators
double parallel_estimate_mean(
    const double* values,
    std::size_t size,
    const ParallelOptions& options
) {
    if (size == 0) {
        throw std::invalid_argument(
            "values must not be empty."
        );
    }

    if (values == nullptr) {
        throw std::invalid_argument(
            "values must not be null."
        );
    }

    const long double total = parallel_reduce<long double>(
        size,
        0.0L,
        [values](std::size_t index) {
            const double value = values[index];

            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "values must contain only finite numbers."
                );
            }

            return static_cast<long double>(value);
        },
        [](long double left, long double right) {
            return left + right;
        },
        options
    );

    const long double mean =
        total / static_cast<long double>(size);

    const double result = static_cast<double>(mean);

    if (!std::isfinite(result)) {
        throw std::overflow_error(
            "The calculated mean is not finite."
        );
    }

    return result;
}

double parallel_estimate_mean(
    const std::vector<double>& values,
    const ParallelOptions& options
) {
    return parallel_estimate_mean(
        values.data(),
        values.size(),
        options
    );
}

double parallel_estimate_pi(
    std::size_t sample_count,
    std::uint64_t seed,
    const ParallelOptions& options
) {
    if (sample_count == 0) {
        throw std::invalid_argument(
            "sample_count must be greater than zero."
        );
    }

    constexpr std::size_t serial_threshold = 10000;

    const std::size_t workers =
        resolve_thread_count(options.thread_count);

    const std::size_t chunk_size =
        options.chunk_size == 0
            ? automatic_chunk_size(sample_count, workers)
            : options.chunk_size;

    const auto ranges =
        make_work_ranges(sample_count, chunk_size);

    std::vector<std::size_t> partial_counts(ranges.size(), 0);

    const auto process_chunk =
        [&ranges, &partial_counts, seed](std::size_t chunk_index) {
            const WorkRange range = ranges[chunk_index];

            std::mt19937_64 generator(
                derive_seed(
                    seed,
                    static_cast<std::uint64_t>(chunk_index)
                )
            );

            std::uniform_real_distribution<double> distribution(
                0.0,
                1.0
            );

            std::size_t inside = 0;

            for (std::size_t index = range.begin;
                 index < range.end;
                 ++index) {
                const double x = distribution(generator);
                const double y = distribution(generator);

                if (x * x + y * y <= 1.0) {
                    ++inside;
                }
            }

            partial_counts[chunk_index] = inside;
        };

    if (workers == 1 || sample_count <= serial_threshold) {
        for (std::size_t index = 0; index < ranges.size(); ++index) {
            process_chunk(index);
        }
    } else {
        parallel_for(
            ranges.size(),
            process_chunk,
            options
        );
    }

    const std::size_t inside_count = std::accumulate(
        partial_counts.begin(),
        partial_counts.end(),
        std::size_t{0}
    );

    return 4.0 * static_cast<double>(inside_count)
        / static_cast<double>(sample_count);
}

} // namespace montecarlo