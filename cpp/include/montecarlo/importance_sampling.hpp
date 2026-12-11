
#pragma once

#include <vector>

namespace montecarlo {

double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& importance_weights
);

}
