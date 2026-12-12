#pragma once

namespace montecarlo {

struct DistributionMoments {
    double mean;
    double variance;
    double skewness;
    double excess_kurtosis;
};

double uniform_pdf(double x, double lower, double upper);
double uniform_cdf(double x, double lower, double upper);
DistributionMoments uniform_moments(double lower, double upper);

double normal_pdf(double x, double mean, double standard_deviation);
double normal_cdf(double x, double mean, double standard_deviation);
DistributionMoments normal_moments(double mean, double standard_deviation);

double exponential_pdf(double x, double rate);
double exponential_cdf(double x, double rate);
DistributionMoments exponential_moments(double rate);

double gamma_pdf(double x, double shape, double scale);
double gamma_cdf(double x, double shape, double scale);
DistributionMoments gamma_moments(double shape, double scale);

double beta_pdf(double x, double alpha, double beta);
double beta_cdf(double x, double alpha, double beta);
DistributionMoments beta_moments(double alpha, double beta);

double lognormal_pdf(double x, double log_mean, double log_standard_deviation);
double lognormal_cdf(double x, double log_mean, double log_standard_deviation);
DistributionMoments lognormal_moments(double log_mean, double log_standard_deviation);

double weibull_pdf(double x, double shape, double scale);
double weibull_cdf(double x, double shape, double scale);
DistributionMoments weibull_moments(double shape, double scale);

double chi_squared_pdf(double x, double degrees_of_freedom);
double chi_squared_cdf(double x, double degrees_of_freedom);
DistributionMoments chi_squared_moments(double degrees_of_freedom);

double student_t_pdf(double x, double degrees_of_freedom);
double student_t_cdf(double x, double degrees_of_freedom);
DistributionMoments student_t_moments(double degrees_of_freedom);

// Discrete distributions: CDFs return P(X <= value).
double binomial_pmf(unsigned int successes, unsigned int trials, double probability);
double binomial_cdf(unsigned int successes, unsigned int trials, double probability);
DistributionMoments binomial_moments(unsigned int trials, double probability);

double poisson_pmf(unsigned int events, double rate);
double poisson_cdf(unsigned int events, double rate);
DistributionMoments poisson_moments(double rate);

} // namespace montecarlo
