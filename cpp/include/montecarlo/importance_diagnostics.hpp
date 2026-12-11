#pragma once

#include <vector>

namespace montecarlo {

double effective_sample_size(
    const std::vector<double>& importance_weights
);

double max_normalised_weight(
    const std::vector<double>& importance_weights
);

std::vector<double> normalised_importance_weights(
    const std::vector<double>& importance_weights
);

}