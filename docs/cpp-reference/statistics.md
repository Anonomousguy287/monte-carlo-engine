# Online and descriptive statistics

`statistics.hpp` contains `OnlineStatistics`, an incremental accumulator for count, mean, population and sample variance, standard deviation, standard error, skewness and excess kurtosis.

The same header also provides batch functions for descriptive statistics, confidence intervals, covariance, correlation, quantiles, medians and percentiles.

The accumulator is useful when observations arrive incrementally and retaining the full sample is unnecessary.
