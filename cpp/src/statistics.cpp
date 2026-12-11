#include "montecarlo/statistics.hpp"

#include <cmath>
#include <stdexcept>

namespace montecarlo {

namespace {

struct RunningStatistics {
    long double mean = 0.0L;
    long double sum_squared_deviations = 0.0L;
    std::size_t count = 0;
};

RunningStatistics calculate_statistics(
    const std::vector<double>& values
) {
    if (values.size() < 2) {
        throw std::invalid_argument(
            "at least two observations are required"
        );
    }

    RunningStatistics stats;

    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "all observations must be finite"
            );
        }

        ++stats.count;

        const long double observation =
            static_cast<long double>(value);

        const long double delta = observation - stats.mean;

        stats.mean += delta /
            static_cast<long double>(stats.count);

        const long double delta_after_update =
            observation - stats.mean;

        stats.sum_squared_deviations +=
            delta * delta_after_update;

        if (
            !std::isfinite(stats.mean) ||
            !std::isfinite(stats.sum_squared_deviations)
        ) {
            throw std::overflow_error(
                "statistical calculation overflowed"
            );
        }
    }

    return stats;
}

double checked_result(long double value) {
    const double result = static_cast<double>(value);

    if (!std::isfinite(result)) {
        throw std::overflow_error(
            "statistical result is not finite"
        );
    }

    return result;
}

}

double sample_variance(const std::vector<double>& values) {
    const RunningStatistics stats = calculate_statistics(values);

    const long double variance =
        stats.sum_squared_deviations /
        static_cast<long double>(stats.count - 1);

    return checked_result(variance);
}

double standard_error(const std::vector<double>& values) {
    const RunningStatistics stats = calculate_statistics(values);

    const long double variance =
        stats.sum_squared_deviations /
        static_cast<long double>(stats.count - 1);

    const long double error =
        std::sqrt(
            variance / static_cast<long double>(stats.count)
        );

    return checked_result(error);
}

std::pair<double, double> confidence_interval(
    const std::vector<double>& values,
    double z_score
) {
    if (!std::isfinite(z_score) || z_score <= 0.0) {
        throw std::invalid_argument(
            "z_score must be finite and greater than zero"
        );
    }

    const RunningStatistics stats = calculate_statistics(values);

    const long double variance =
        stats.sum_squared_deviations /
        static_cast<long double>(stats.count - 1);

    const long double error =
        std::sqrt(
            variance / static_cast<long double>(stats.count)
        );

    const long double margin =
        static_cast<long double>(z_score) * error;

    const double lower = checked_result(stats.mean - margin);
    const double upper = checked_result(stats.mean + margin);

    return {lower, upper};
}

}