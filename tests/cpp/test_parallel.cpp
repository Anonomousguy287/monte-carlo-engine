
#include "montecarlo/parallel.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using montecarlo::ParallelOptions;
using montecarlo::ThreadPool;
using montecarlo::WorkRange;

TEST(ParallelWorkloadTests, MakesContiguousRanges) {
    const auto ranges = montecarlo::make_work_ranges(10, 3);

    ASSERT_EQ(ranges.size(), 4U);
    EXPECT_EQ(ranges[0].begin, 0U);
    EXPECT_EQ(ranges[0].end, 3U);
    EXPECT_EQ(ranges[1].begin, 3U);
    EXPECT_EQ(ranges[1].end, 6U);
    EXPECT_EQ(ranges[2].begin, 6U);
    EXPECT_EQ(ranges[2].end, 9U);
    EXPECT_EQ(ranges[3].begin, 9U);
    EXPECT_EQ(ranges[3].end, 10U);

    std::size_t covered = 0;
    for (const WorkRange& range : ranges) {
        EXPECT_FALSE(range.empty());
        covered += range.size();
    }

    EXPECT_EQ(covered, 10U);
}

TEST(ParallelWorkloadTests, EmptyWorkloadProducesNoRanges) {
    EXPECT_TRUE(montecarlo::make_work_ranges(0, 4).empty());
}

TEST(ParallelWorkloadTests, RejectsZeroChunkSize) {
    EXPECT_THROW(montecarlo::make_work_ranges(5, 0), std::invalid_argument);
}

TEST(ParallelWorkloadTests, AutomaticChunkSizeIsPositive) {
    EXPECT_GT(montecarlo::automatic_chunk_size(100, 4), 0U);
    EXPECT_EQ(montecarlo::automatic_chunk_size(0, 4), 1U);
}

TEST(ParallelWorkloadTests, ResolvesDefaultThreadCountToAtLeastOne) {
    EXPECT_GE(montecarlo::default_thread_count(), 1U);
    EXPECT_GE(montecarlo::resolve_thread_count(0), 1U);
    EXPECT_EQ(montecarlo::resolve_thread_count(3), 3U);
}

TEST(ParallelSeedTests, SeedDerivationIsDeterministic) {
    EXPECT_EQ(
        montecarlo::derive_seed(1234, 7),
        montecarlo::derive_seed(1234, 7)
    );
}

TEST(ParallelSeedTests, DifferentStreamIdentifiersNormallyProduceDifferentSeeds) {
    EXPECT_NE(montecarlo::derive_seed(1234, 0), montecarlo::derive_seed(1234, 1));
    EXPECT_NE(montecarlo::derive_seed(1234, 1), montecarlo::derive_seed(1234, 2));
}

TEST(ThreadPoolTests, ExecutesSubmittedTasks) {
    ThreadPool pool(3);

    auto first = pool.submit([] { return 20; });
    auto second = pool.submit([] { return 22; });

    EXPECT_EQ(first.get(), 20);
    EXPECT_EQ(second.get(), 22);
}

TEST(ThreadPoolTests, ReusesWorkersForManyTasks) {
    ThreadPool pool(4);
    std::atomic<std::size_t> completed{0};

    std::vector<std::future<void>> futures;

    for (std::size_t index = 0; index < 100; ++index) {
        futures.push_back(pool.submit([&completed] {
            completed.fetch_add(1, std::memory_order_relaxed);
        }));
    }

    for (auto& future : futures) {
        future.get();
    }

    EXPECT_EQ(completed.load(), 100U);
}

TEST(ThreadPoolTests, PropagatesTaskExceptionsThroughFuture) {
    ThreadPool pool(2);

    auto result = pool.submit([]() -> int {
        throw std::runtime_error("task failed");
    });

    EXPECT_THROW(result.get(), std::runtime_error);
}

TEST(ThreadPoolTests, CompletesQueuedTasksWhenShuttingDown) {
    std::atomic<int> completed{0};

    {
        ThreadPool pool(2);

        for (int index = 0; index < 20; ++index) {
            pool.submit([&completed] {
                completed.fetch_add(1, std::memory_order_relaxed);
            });
        }
    }

    EXPECT_EQ(completed.load(), 20);
}

TEST(ThreadPoolTests, RejectsSubmissionAfterShutdown) {
    ThreadPool pool(1);
    pool.shutdown();

    EXPECT_THROW(pool.submit([] {}), std::runtime_error);
    EXPECT_TRUE(pool.is_stopping());
}

TEST(ParallelForTests, ExecutesEveryIndexExactlyOnce) {
    constexpr std::size_t item_count = 257;

    std::vector<std::atomic<int>> visits(item_count);

    for (auto& visit : visits) {
        visit.store(0);
    }

    ThreadPool pool(4);

    montecarlo::parallel_for(
        pool,
        item_count,
        [&visits](std::size_t index) {
            visits[index].fetch_add(1, std::memory_order_relaxed);
        },
        11
    );

    for (const auto& visit : visits) {
        EXPECT_EQ(visit.load(), 1);
    }
}

TEST(ParallelForTests, HandlesEmptyWorkload) {
    ThreadPool pool(2);

    EXPECT_NO_THROW(
        montecarlo::parallel_for(pool, 0, [](std::size_t) {})
    );
}

TEST(ParallelForTests, PropagatesExceptionsAfterAllTasksFinish) {
    ThreadPool pool(4);
    std::atomic<std::size_t> completed{0};

    EXPECT_THROW(
        montecarlo::parallel_for(
            pool,
            100,
            [&completed](std::size_t index) {
                completed.fetch_add(1, std::memory_order_relaxed);

                if (index == 17) {
                    throw std::runtime_error("parallel iteration failed");
                }
            },
            1
        ),
        std::runtime_error
    );

    EXPECT_EQ(completed.load(), 100U);

    auto follow_up = pool.submit([] { return 42; });
    EXPECT_EQ(follow_up.get(), 42);
}

TEST(ParallelForTests, HandlesUnevenWorkloads) {
    std::vector<std::size_t> output(103, 0);

    ParallelOptions options;
    options.thread_count = 3;
    options.chunk_size = 7;

    montecarlo::parallel_for(
        output.size(),
        [&output](std::size_t index) {
            output[index] = index + 1;
        },
        options
    );

    for (std::size_t index = 0; index < output.size(); ++index) {
        EXPECT_EQ(output[index], index + 1);
    }
}

TEST(ParallelRngTests, ParallelRandomGenerationIsRepeatable) {
    ParallelOptions options;
    options.thread_count = 4;
    options.chunk_size = 37;

    const auto first = montecarlo::parallel_uniform_samples(1000, 98765, options);
    const auto second = montecarlo::parallel_uniform_samples(1000, 98765, options);

    ASSERT_EQ(first.size(), second.size());
    EXPECT_EQ(first, second);
}

TEST(ParallelRngTests, DifferentSeedsProduceDifferentSequences) {
    ParallelOptions options;
    options.thread_count = 3;
    options.chunk_size = 25;

    const auto first = montecarlo::parallel_uniform_samples(200, 10, options);
    const auto second = montecarlo::parallel_uniform_samples(200, 11, options);

    EXPECT_NE(first, second);
}

TEST(ParallelRngTests, UniformSamplesStayInUnitInterval) {
    ParallelOptions options;
    options.thread_count = 4;

    const auto values = montecarlo::parallel_uniform_samples(5000, 123, options);

    ASSERT_EQ(values.size(), 5000U);

    for (double value : values) {
        EXPECT_GE(value, 0.0);
        EXPECT_LT(value, 1.0);
    }
}

TEST(ParallelRngTests, NormalSamplerValidatesParameters) {
    EXPECT_THROW(
        montecarlo::parallel_normal_samples(10, 0.0, -1.0, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::parallel_normal_samples(
            10,
            std::numeric_limits<double>::infinity(),
            1.0,
            42
        ),
        std::invalid_argument
    );
}

TEST(ParallelRngTests, NormalSamplesHavePlausibleMeanAndVariance) {
    ParallelOptions options;
    options.thread_count = 4;
    options.chunk_size = 1000;

    const auto values = montecarlo::parallel_normal_samples(
        100000,
        2.0,
        3.0,
        555,
        options
    );

    const double mean = montecarlo::parallel_estimate_mean(values, options);
    EXPECT_NEAR(mean, 2.0, 0.06);

    long double squared_deviations = 0.0L;

    for (double value : values) {
        const long double difference =
            static_cast<long double>(value) - 2.0L;

        squared_deviations += difference * difference;
    }

    const double variance = static_cast<double>(
        squared_deviations / static_cast<long double>(values.size())
    );

    EXPECT_NEAR(variance, 9.0, 0.25);
}

TEST(ParallelBatchTests, ExecutesOneCallbackPerBatch) {
    ThreadPool pool(3);

    std::atomic<std::size_t> batch_count{0};
    std::atomic<std::size_t> item_count{0};

    montecarlo::parallel_batches(
        pool,
        101,
        4321,
        [&batch_count, &item_count](
            std::size_t begin,
            std::size_t end,
            std::mt19937_64& generator
        ) {
            EXPECT_LT(begin, end);

            (void)generator();

            batch_count.fetch_add(1, std::memory_order_relaxed);
            item_count.fetch_add(end - begin, std::memory_order_relaxed);
        },
        10
    );

    EXPECT_EQ(batch_count.load(), 11U);
    EXPECT_EQ(item_count.load(), 101U);
}

TEST(ParallelMapTests, PreservesInputOrder) {
    ParallelOptions options;
    options.thread_count = 4;
    options.chunk_size = 3;

    const auto squares = montecarlo::parallel_map(
        50,
        [](std::size_t index) {
            return index * index;
        },
        options
    );

    ASSERT_EQ(squares.size(), 50U);

    for (std::size_t index = 0; index < squares.size(); ++index) {
        EXPECT_EQ(squares[index], index * index);
    }
}

TEST(ParallelReduceTests, SumsValuesAcrossChunks) {
    ParallelOptions options;
    options.thread_count = 4;
    options.chunk_size = 13;

    const long long total = montecarlo::parallel_reduce<long long>(
        100,
        0,
        [](std::size_t index) {
            return static_cast<long long>(index + 1);
        },
        [](long long left, long long right) {
            return left + right;
        },
        options
    );

    EXPECT_EQ(total, 5050);
}

TEST(ParallelEstimatorTests, EstimatesMean) {
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0, 5.0};

    EXPECT_DOUBLE_EQ(
        montecarlo::parallel_estimate_mean(values),
        3.0
    );
}

TEST(ParallelEstimatorTests, RejectsEmptyOrNonFiniteMeanInput) {
    EXPECT_THROW(
        montecarlo::parallel_estimate_mean({}),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::parallel_estimate_mean(
            {1.0, std::numeric_limits<double>::quiet_NaN()}
        ),
        std::invalid_argument
    );
}

TEST(ParallelEstimatorTests, EstimatesPiWithinMonteCarloTolerance) {
    ParallelOptions options;
    options.thread_count = 4;
    options.chunk_size = 10000;

    const double estimate = montecarlo::parallel_estimate_pi(
        500000,
        123456,
        options
    );

    EXPECT_NEAR(estimate, 3.141592653589793, 0.01);
}

TEST(ParallelEstimatorTests, PiResultDoesNotDependOnSequentialOrParallelExecution) {
    ParallelOptions single_thread;
    single_thread.thread_count = 1;
    single_thread.chunk_size = 10000;

    ParallelOptions multiple_threads;
    multiple_threads.thread_count = 4;
    multiple_threads.chunk_size = 10000;

    const double sequential = montecarlo::parallel_estimate_pi(
        200000,
        123456,
        single_thread
    );

    const double parallel = montecarlo::parallel_estimate_pi(
        200000,
        123456,
        multiple_threads
    );

    EXPECT_DOUBLE_EQ(sequential, parallel);
}

TEST(ParallelEstimatorTests, RejectsZeroPiSamples) {
    EXPECT_THROW(
        montecarlo::parallel_estimate_pi(0, 123),
        std::invalid_argument
    );
}

TEST(ParallelRngTests, HandlesZeroUniformSamples) {
    const auto values = montecarlo::parallel_uniform_samples(0, 123);

    EXPECT_TRUE(values.empty());
}

TEST(ParallelRngTests, HandlesZeroNormalSamples) {
    const auto values = montecarlo::parallel_normal_samples(
        0,
        2.0,
        1.0,
        123
    );

    EXPECT_TRUE(values.empty());
}

TEST(ParallelRngTests, ZeroStandardDeviationProducesConstantSamples) {
    const auto values = montecarlo::parallel_normal_samples(
        100,
        5.0,
        0.0,
        123
    );

    ASSERT_EQ(values.size(), 100U);

    for (double value : values) {
        EXPECT_DOUBLE_EQ(value, 5.0);
    }
}

TEST(ParallelRngTests, ResultsDoNotDependOnWorkerScheduling) {
    ParallelOptions single_thread;
    single_thread.thread_count = 1;
    single_thread.chunk_size = 25;

    ParallelOptions multiple_threads;
    multiple_threads.thread_count = 4;
    multiple_threads.chunk_size = 25;

    const auto first = montecarlo::parallel_uniform_samples(
        1000,
        98765,
        single_thread
    );

    const auto second = montecarlo::parallel_uniform_samples(
        1000,
        98765,
        multiple_threads
    );

    EXPECT_EQ(first, second);
}

}
