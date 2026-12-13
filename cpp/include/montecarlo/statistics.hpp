#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace montecarlo {

class OnlineStatistics {
public:
    OnlineStatistics() = default;

    void add(double value);

    std::size_t count() const noexcept;
    double mean() const;
    double population_variance() const;
    double sample_variance() const;
    double sample_standard_deviation() const;
    double standard_error() const;
    double skewness() const;
    double excess_kurtosis() const;

private:
    std::size_t count_ = 0;
    long double mean_ = 0.0L;
    long double m2_ = 0.0L;
    long double m3_ = 0.0L;
    long double m4_ = 0.0L;
};

double population_variance(const std::vector<double>& values);
double sample_variance(const std::vector<double>& values);
double sample_standard_deviation(const std::vector<double>& values);
double standard_error(const std::vector<double>& values);

std::pair<double, double> confidence_interval(
    const std::vector<double>& values,
    double z_score
);

double covariance(
    const std::vector<double>& first,
    const std::vector<double>& second
);
double correlation(
    const std::vector<double>& first,
    const std::vector<double>& second
);

double quantile(const std::vector<double>& values, double probability);
double median(const std::vector<double>& values);
double percentile(const std::vector<double>& values, double percentile_value);

double skewness(const std::vector<double>& values);
double excess_kurtosis(const std::vector<double>& values);

}
