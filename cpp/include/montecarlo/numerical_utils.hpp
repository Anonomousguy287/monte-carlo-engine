#pragma once

#include <string>
#include <vector>

namespace montecarlo {

bool all_finite(const std::vector<double>& values);

double compensated_sum(const std::vector<double>& values);

double compensated_mean(const std::vector<double>& values);

void validate_finite(double value, const std::string& parameter_name);

void validate_positive(double value, const std::string& parameter_name);

void validate_non_negative(double value, const std::string& parameter_name);

void validate_probability(double value, const std::string& parameter_name);

}
