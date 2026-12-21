#pragma once

/**
 * @file importance_diagnostics.hpp
 * @brief Diagnostics for importance-sampling weights.
 *
 * Provides weight normalisation and measures that help assess how
 * concentrated or informative a set of importance weights is.
 */

#include <vector>

namespace montecarlo {

/// Effective number of samples represented by the supplied importance weights.
double effective_sample_size(
    const std::vector<double>& importance_weights
);

/// Largest weight after normalising the supplied importance weights.
double max_normalised_weight(
    const std::vector<double>& importance_weights
);

/// Return the weights scaled to sum to one.
std::vector<double> normalised_importance_weights(
    const std::vector<double>& importance_weights
);

}