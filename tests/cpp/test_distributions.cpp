#include "montecarlo/distributions.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>

using namespace montecarlo;

TEST(UniformDistribution, PdfCdfAndMoments) {
    EXPECT_DOUBLE_EQ(uniform_pdf(1.0, 0.0, 2.0), 0.5);
    EXPECT_DOUBLE_EQ(uniform_cdf(1.0, 0.0, 2.0), 0.5);
    const auto result = uniform_moments(0.0, 2.0);
    EXPECT_DOUBLE_EQ(result.mean, 1.0);
    EXPECT_DOUBLE_EQ(result.variance, 1.0 / 3.0);
}

TEST(NormalDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(normal_pdf(0.0, 0.0, 1.0), 0.3989422804014327, 1e-12);
    EXPECT_NEAR(normal_cdf(0.0, 0.0, 1.0), 0.5, 1e-12);
    const auto result = normal_moments(3.0, 2.0);
    EXPECT_DOUBLE_EQ(result.mean, 3.0);
    EXPECT_DOUBLE_EQ(result.variance, 4.0);
}

TEST(ExponentialDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(exponential_pdf(0.0, 2.0), 2.0, 1e-12);
    EXPECT_NEAR(exponential_cdf(1.0, 2.0), 1.0 - std::exp(-2.0), 1e-12);
    EXPECT_DOUBLE_EQ(exponential_moments(2.0).mean, 0.5);
}

TEST(GammaDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(gamma_pdf(1.0, 1.0, 1.0), std::exp(-1.0), 1e-12);
    EXPECT_NEAR(gamma_cdf(1.0, 1.0, 1.0), 1.0 - std::exp(-1.0), 1e-10);
    EXPECT_DOUBLE_EQ(gamma_moments(2.0, 3.0).mean, 6.0);
}

TEST(BetaDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(beta_pdf(0.5, 1.0, 1.0), 1.0, 1e-12);
    EXPECT_NEAR(beta_cdf(0.5, 1.0, 1.0), 0.5, 1e-10);
    EXPECT_DOUBLE_EQ(beta_moments(2.0, 2.0).mean, 0.5);
}

TEST(LognormalDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(lognormal_cdf(1.0, 0.0, 1.0), 0.5, 1e-12);
    EXPECT_GT(lognormal_pdf(1.0, 0.0, 1.0), 0.0);
    EXPECT_GT(lognormal_moments(0.0, 1.0).variance, 0.0);
}

TEST(WeibullDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(weibull_pdf(0.0, 1.0, 2.0), 0.5, 1e-12);
    EXPECT_NEAR(weibull_cdf(2.0, 1.0, 2.0), 1.0 - std::exp(-1.0), 1e-12);
    EXPECT_NEAR(weibull_moments(1.0, 2.0).mean, 2.0, 1e-12);
}

TEST(ChiSquaredDistribution, MatchesGammaDistribution) {
    EXPECT_NEAR(chi_squared_pdf(2.0, 2.0), gamma_pdf(2.0, 1.0, 2.0), 1e-12);
    EXPECT_NEAR(chi_squared_cdf(2.0, 2.0), 1.0 - std::exp(-1.0), 1e-10);
    EXPECT_DOUBLE_EQ(chi_squared_moments(4.0).variance, 8.0);
}

TEST(StudentTDistribution, PdfCdfAndMoments) {
    EXPECT_NEAR(student_t_cdf(0.0, 5.0), 0.5, 1e-12);
    EXPECT_GT(student_t_pdf(0.0, 5.0), 0.0);
    EXPECT_DOUBLE_EQ(student_t_moments(5.0).variance, 5.0 / 3.0);
}

TEST(DiscreteDistributions, BinomialAndPoissonPmf) {
    EXPECT_NEAR(binomial_pmf(2, 4, 0.5), 0.375, 1e-12);
    EXPECT_NEAR(poisson_pmf(0, 2.0), std::exp(-2.0), 1e-12);
}

TEST(DistributionValidation, RejectsInvalidParameters) {
    EXPECT_THROW(uniform_pdf(0.0, 2.0, 1.0), std::invalid_argument);
    EXPECT_THROW(normal_pdf(0.0, 0.0, 0.0), std::invalid_argument);
    EXPECT_THROW(exponential_cdf(1.0, -1.0), std::invalid_argument);
    EXPECT_THROW(beta_pdf(0.5, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(binomial_pmf(1, 2, 1.5), std::invalid_argument);
    EXPECT_THROW(poisson_pmf(1, -1.0), std::invalid_argument);
}
