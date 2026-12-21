/**
 * @file distributions.cpp
 * @brief Probability density, cumulative distribution, and moment calculations for supported distributions.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/distributions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace montecarlo {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr int max_iterations = 10000;
constexpr double epsilon = 1e-14;
constexpr double tiny = 1e-300;

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void require_positive(double value, const char* name) {
    require_finite(value, name);
    if (value <= 0.0) {
        throw std::invalid_argument(std::string(name) + " must be greater than zero");
    }
}

void require_probability(double value) {
    require_finite(value, "probability");
    if (value < 0.0 || value > 1.0) {
        throw std::invalid_argument("probability must be between zero and one");
    }
}

void require_interval(double lower, double upper) {
    require_finite(lower, "lower");
    require_finite(upper, "upper");
    if (lower >= upper) {
        throw std::invalid_argument("lower must be less than upper");
    }
}

double regularized_gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) {
        double term = 1.0 / a;
        double sum = term;
        double ap = a;
        bool converged = false;
        for (int i = 0; i < max_iterations; ++i) {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if (std::abs(term) <= std::abs(sum) * epsilon) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            throw std::runtime_error("Gamma CDF series failed to converge");
        }
        return std::clamp(sum * std::exp(-x + a * std::log(x) - std::lgamma(a)), 0.0, 1.0);
    }

    double b = x + 1.0 - a;
    double c = 1.0 / tiny;
    double d = 1.0 / b;
    double h = d;
    bool converged = false;
    for (int i = 1; i <= max_iterations; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < epsilon) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        throw std::runtime_error("Gamma CDF continued fraction failed to converge");
    }
    const double q = std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
    return std::clamp(1.0 - q, 0.0, 1.0);
}

double beta_continued_fraction(double a, double b, double x) {
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < tiny) d = tiny;
    d = 1.0 / d;
    double h = d;
    bool converged = false;

    for (int m = 1; m <= max_iterations; ++m) {
        const int m2 = 2 * m;
        double aa = static_cast<double>(m) * (b - m) * x /
                    ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + m) * (qab + m) * x /
             ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < epsilon) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        throw std::runtime_error("Beta CDF continued fraction failed to converge");
    }
    return h;
}

double regularized_beta(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) -
                                  std::lgamma(b) + a * std::log(x) +
                                  b * std::log1p(-x));
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return std::clamp(front * beta_continued_fraction(a, b, x) / a, 0.0, 1.0);
    }
    return std::clamp(1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b, 0.0, 1.0);
}


}

double uniform_pdf(double x, double lower, double upper) {
    require_interval(lower, upper);
    require_finite(x, "x");
    return (x < lower || x > upper) ? 0.0 : 1.0 / (upper - lower);
}

double uniform_cdf(double x, double lower, double upper) {
    require_interval(lower, upper);
    require_finite(x, "x");
    if (x <= lower) return 0.0;
    if (x >= upper) return 1.0;
    return (x - lower) / (upper - lower);
}

DistributionMoments uniform_moments(double lower, double upper) {
    require_interval(lower, upper);
    const double width = upper - lower;
    const double mean = lower / 2.0 + upper / 2.0;
    return {mean, (width / std::sqrt(12.0)) * (width / std::sqrt(12.0)), 0.0, -6.0 / 5.0};
}

double normal_pdf(double x, double mean, double standard_deviation) {
    require_finite(x, "x");
    require_finite(mean, "mean");
    require_positive(standard_deviation, "standard_deviation");
    const double z = (x - mean) / standard_deviation;
    return std::exp(-0.5 * z * z) / (standard_deviation * std::sqrt(2.0 * pi));
}

double normal_cdf(double x, double mean, double standard_deviation) {
    require_finite(x, "x");
    require_finite(mean, "mean");
    require_positive(standard_deviation, "standard_deviation");
    return 0.5 * std::erfc(-(x - mean) / (standard_deviation * std::sqrt(2.0)));
}

DistributionMoments normal_moments(double mean, double standard_deviation) {
    require_finite(mean, "mean");
    require_positive(standard_deviation, "standard_deviation");
    return {mean, standard_deviation * standard_deviation, 0.0, 0.0};
}

double exponential_pdf(double x, double rate) {
    require_positive(rate, "rate");
    require_finite(x, "x");
    return x < 0.0 ? 0.0 : rate * std::exp(-rate * x);
}

double exponential_cdf(double x, double rate) {
    require_positive(rate, "rate");
    require_finite(x, "x");
    return x <= 0.0 ? 0.0 : -std::expm1(-rate * x);
}

DistributionMoments exponential_moments(double rate) {
    require_positive(rate, "rate");
    return {1.0 / rate, 1.0 / (rate * rate), 2.0, 6.0};
}

double gamma_pdf(double x, double shape, double scale) {
    require_positive(shape, "shape");
    require_positive(scale, "scale");
    require_finite(x, "x");
    if (x < 0.0) return 0.0;
    if (x == 0.0) {
        if (shape < 1.0) return std::numeric_limits<double>::infinity();
        if (shape == 1.0) return 1.0 / scale;
        return 0.0;
    }
    return std::exp((shape - 1.0) * std::log(x) - x / scale -
                    std::lgamma(shape) - shape * std::log(scale));
}

double gamma_cdf(double x, double shape, double scale) {
    require_positive(shape, "shape");
    require_positive(scale, "scale");
    require_finite(x, "x");
    return x <= 0.0 ? 0.0 : regularized_gamma_p(shape, x / scale);
}

DistributionMoments gamma_moments(double shape, double scale) {
    require_positive(shape, "shape");
    require_positive(scale, "scale");
    return {shape * scale, shape * scale * scale, 2.0 / std::sqrt(shape), 6.0 / shape};
}

double beta_pdf(double x, double alpha, double beta) {
    require_positive(alpha, "alpha");
    require_positive(beta, "beta");
    require_finite(x, "x");
    if (x < 0.0 || x > 1.0) return 0.0;
    if (x == 0.0) {
        if (alpha < 1.0) return std::numeric_limits<double>::infinity();
        if (alpha > 1.0) return 0.0;
    }
    if (x == 1.0) {
        if (beta < 1.0) return std::numeric_limits<double>::infinity();
        if (beta > 1.0) return 0.0;
    }
    if (x == 0.0 || x == 1.0) return std::exp(std::lgamma(alpha + beta) -
        std::lgamma(alpha) - std::lgamma(beta));
    return std::exp((alpha - 1.0) * std::log(x) + (beta - 1.0) * std::log1p(-x) +
                    std::lgamma(alpha + beta) - std::lgamma(alpha) - std::lgamma(beta));
}

double beta_cdf(double x, double alpha, double beta) {
    require_positive(alpha, "alpha");
    require_positive(beta, "beta");
    require_finite(x, "x");
    return regularized_beta(alpha, beta, x);
}

DistributionMoments beta_moments(double alpha, double beta) {
    require_positive(alpha, "alpha");
    require_positive(beta, "beta");
    const double sum = alpha + beta;
    const double mean = alpha / sum;
    const double variance = alpha * beta / (sum * sum * (sum + 1.0));
    const double skewness = 2.0 * (beta - alpha) * std::sqrt(sum + 1.0) /
        ((sum + 2.0) * std::sqrt(alpha * beta));
    const double kurtosis = 6.0 * (((alpha - beta) * (alpha - beta) * (sum + 1.0)) -
        alpha * beta * (sum + 2.0)) /
        (alpha * beta * (sum + 2.0) * (sum + 3.0));
    return {mean, variance, skewness, kurtosis};
}

double lognormal_pdf(double x, double log_mean, double log_standard_deviation) {
    require_finite(log_mean, "log_mean");
    require_positive(log_standard_deviation, "log_standard_deviation");
    require_finite(x, "x");
    if (x <= 0.0) return 0.0;
    const double z = (std::log(x) - log_mean) / log_standard_deviation;
    return std::exp(-0.5 * z * z) /
        (x * log_standard_deviation * std::sqrt(2.0 * pi));
}

double lognormal_cdf(double x, double log_mean, double log_standard_deviation) {
    require_finite(log_mean, "log_mean");
    require_positive(log_standard_deviation, "log_standard_deviation");
    require_finite(x, "x");
    if (x <= 0.0) return 0.0;
    return normal_cdf(std::log(x), log_mean, log_standard_deviation);
}

DistributionMoments lognormal_moments(double log_mean, double log_standard_deviation) {
    require_finite(log_mean, "log_mean");
    require_positive(log_standard_deviation, "log_standard_deviation");
    const double variance_parameter = log_standard_deviation * log_standard_deviation;
    const double exp_variance = std::exp(variance_parameter);
    const double mean = std::exp(log_mean + variance_parameter / 2.0);
    const double variance = (exp_variance - 1.0) * std::exp(2.0 * log_mean + variance_parameter);
    const double skewness = (exp_variance + 2.0) * std::sqrt(exp_variance - 1.0);
    const double kurtosis = std::exp(4.0 * variance_parameter) +
        2.0 * std::exp(3.0 * variance_parameter) +
        3.0 * std::exp(2.0 * variance_parameter) - 6.0;
    return {mean, variance, skewness, kurtosis};
}

double weibull_pdf(double x, double shape, double scale) {
    require_positive(shape, "shape");
    require_positive(scale, "scale");
    require_finite(x, "x");
    if (x < 0.0) return 0.0;
    if (x == 0.0) {
        if (shape < 1.0) return std::numeric_limits<double>::infinity();
        if (shape == 1.0) return 1.0 / scale;
        return 0.0;
    }
    const double ratio = x / scale;
    return (shape / scale) * std::pow(ratio, shape - 1.0) * std::exp(-std::pow(ratio, shape));
}

double weibull_cdf(double x, double shape, double scale) {
    require_positive(shape, "shape");
    require_positive(scale, "scale");
    require_finite(x, "x");
    return x <= 0.0 ? 0.0 : -std::expm1(-std::pow(x / scale, shape));
}

DistributionMoments weibull_moments(double shape, double scale) {
    require_positive(shape, "shape");
    require_positive(scale, "scale");
    const double first = std::tgamma(1.0 + 1.0 / shape);
    const double second = std::tgamma(1.0 + 2.0 / shape);
    const double third = std::tgamma(1.0 + 3.0 / shape);
    const double fourth = std::tgamma(1.0 + 4.0 / shape);
    const double mean = scale * first;
    const double variance = scale * scale * (second - first * first);
    const double central3 = scale * scale * scale * (third - 3.0 * first * second + 2.0 * first * first * first);
    const double central4 = std::pow(scale, 4) * (fourth - 4.0 * first * third +
        6.0 * first * first * second - 3.0 * std::pow(first, 4));
    return {mean, variance, central3 / std::pow(variance, 1.5), central4 / (variance * variance) - 3.0};
}

double chi_squared_pdf(double x, double degrees_of_freedom) {
    require_positive(degrees_of_freedom, "degrees_of_freedom");
    return gamma_pdf(x, degrees_of_freedom / 2.0, 2.0);
}

double chi_squared_cdf(double x, double degrees_of_freedom) {
    require_positive(degrees_of_freedom, "degrees_of_freedom");
    return gamma_cdf(x, degrees_of_freedom / 2.0, 2.0);
}

DistributionMoments chi_squared_moments(double degrees_of_freedom) {
    require_positive(degrees_of_freedom, "degrees_of_freedom");
    return {degrees_of_freedom, 2.0 * degrees_of_freedom,
            std::sqrt(8.0 / degrees_of_freedom), 12.0 / degrees_of_freedom};
}

double student_t_pdf(double x, double degrees_of_freedom) {
    require_finite(x, "x");
    require_positive(degrees_of_freedom, "degrees_of_freedom");
    return std::exp(std::lgamma((degrees_of_freedom + 1.0) / 2.0) -
        std::lgamma(degrees_of_freedom / 2.0)) /
        (std::sqrt(degrees_of_freedom * pi) *
         std::pow(1.0 + x * x / degrees_of_freedom, (degrees_of_freedom + 1.0) / 2.0));
}

double student_t_cdf(double x, double degrees_of_freedom) {
    require_finite(x, "x");
    require_positive(degrees_of_freedom, "degrees_of_freedom");
    const double beta_value = regularized_beta(degrees_of_freedom / 2.0, 0.5,
        degrees_of_freedom / (degrees_of_freedom + x * x));
    return x >= 0.0 ? 1.0 - 0.5 * beta_value : 0.5 * beta_value;
}

DistributionMoments student_t_moments(double degrees_of_freedom) {
    require_positive(degrees_of_freedom, "degrees_of_freedom");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double mean = degrees_of_freedom > 1.0 ? 0.0 : nan;
    const double variance = degrees_of_freedom > 2.0 ? degrees_of_freedom / (degrees_of_freedom - 2.0) :
        (degrees_of_freedom > 1.0 ? std::numeric_limits<double>::infinity() : nan);
    const double skewness = degrees_of_freedom > 3.0 ? 0.0 : nan;
    const double kurtosis = degrees_of_freedom > 4.0 ? 6.0 / (degrees_of_freedom - 4.0) : nan;
    return {mean, variance, skewness, kurtosis};
}

double binomial_cdf(unsigned int successes, unsigned int trials, double probability) {
    require_probability(probability);
    if (successes >= trials) return 1.0;
    if (probability == 0.0) return 1.0;
    if (probability == 1.0) return 0.0;
    return regularized_beta(static_cast<double>(trials - successes),
                            static_cast<double>(successes) + 1.0,
                            1.0 - probability);
}

DistributionMoments binomial_moments(unsigned int trials, double probability) {
    require_probability(probability);
    const double n = static_cast<double>(trials);
    const double q = 1.0 - probability;
    const double variance = n * probability * q;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double skewness = variance > 0.0
        ? (1.0 - 2.0 * probability) / std::sqrt(variance) : nan;
    const double excess_kurtosis = variance > 0.0
        ? (1.0 - 6.0 * probability * q) / variance : nan;
    return {n * probability, variance, skewness, excess_kurtosis};
}

double binomial_pmf(unsigned int successes, unsigned int trials, double probability) {
    require_probability(probability);
    if (successes > trials) return 0.0;
    if (probability == 0.0) return successes == 0 ? 1.0 : 0.0;
    if (probability == 1.0) return successes == trials ? 1.0 : 0.0;
    const double log_coefficient = std::lgamma(trials + 1.0) -
        std::lgamma(successes + 1.0) - std::lgamma(trials - successes + 1.0);
    return std::exp(log_coefficient + successes * std::log(probability) +
        (trials - successes) * std::log1p(-probability));
}

double poisson_cdf(unsigned int events, double rate) {
    require_finite(rate, "rate");
    if (rate < 0.0) throw std::invalid_argument("rate must be non-negative");
    if (rate == 0.0) return 1.0;
    return std::clamp(1.0 - regularized_gamma_p(
        static_cast<double>(events) + 1.0, rate), 0.0, 1.0);
}

DistributionMoments poisson_moments(double rate) {
    require_finite(rate, "rate");
    if (rate < 0.0) throw std::invalid_argument("rate must be non-negative");
    if (rate == 0.0) {
        return {0.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN()};
    }
    return {rate, rate, 1.0 / std::sqrt(rate), 1.0 / rate};
}

double poisson_pmf(unsigned int events, double rate) {
    require_finite(rate, "rate");
    if (rate < 0.0) throw std::invalid_argument("rate must be non-negative");
    if (rate == 0.0) return events == 0 ? 1.0 : 0.0;
    return std::exp(-rate + events * std::log(rate) - std::lgamma(events + 1.0));
}

}
