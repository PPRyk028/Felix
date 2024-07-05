#include "epa_witness.h"
#include "epa_expand.h"
#include "epa_hull.h"
#include "physics/geometry/support.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace physics::geometry::detail {

std::optional<EPAWitnesses> reconstruct_epa_witnesses(const EPAResult &result) {
    if (result.status != EPAStatus::Converged || !result.feature) {
        return std::nullopt;
    }
    const EPAFeature &feature = *result.feature;
    if (!finite(feature.normal) || !finite(feature.closest_point) || !std::isfinite(feature.face_offset) ||
        !(feature.face_offset > 0.0) || !std::isfinite(feature.uncertainty) || !(feature.uncertainty > 0.0) ||
        !std::isfinite(result.uncertainty) || result.uncertainty < feature.uncertainty ||
        !std::isfinite(result.lower_bound) || result.lower_bound < 0.0 || !std::isfinite(result.upper_bound) ||
        !(result.upper_bound > 0.0) || result.upper_bound < result.lower_bound ||
        !std::isfinite(result.normal_separation_upper_bound) ||
        result.normal_separation_upper_bound < result.upper_bound) {
        return std::nullopt;
    }
    // Dimensionless budget for three products/additions, weight summation,
    // normal length and the final rescaling. Geometric error comes from EPA.
    constexpr double arithmetic_error = 32.0 * std::numeric_limits<double>::epsilon();
    if (std::abs(math::length(feature.normal) - 1.0) > arithmetic_error) {
        return std::nullopt;
    }
    double scale = std::max(feature.face_offset, coordinate_scale(feature.closest_point));
    double sum = 0.0;
    for (int i = 0; i < 3; ++i) {
        const SupportPoint &support = result.supports[i];
        if (!finite(support.a) || !finite(support.b) || !finite(support.w) || !std::isfinite(feature.weights[i]) ||
            feature.weights[i] < -arithmetic_error) {
            return std::nullopt;
        }
        scale = std::max(scale, point_scale(support));
        sum += feature.weights[i];
    }
    if (std::abs(sum - 1.0) > arithmetic_error) {
        return std::nullopt;
    }
    math::Vec3 a{}, b{}, w{};
    for (int i = 0; i < 3; ++i) {
        const SupportPoint &support = result.supports[i];
        if (!valid_point(support, scale)) {
            return std::nullopt;
        }
        a = a + (support.a / scale) * feature.weights[i];
        b = b + (support.b / scale) * feature.weights[i];
        w = w + (support.w / scale) * feature.weights[i];
    }
    const EPAWitnesses witnesses{a * scale, b * scale, result.uncertainty + arithmetic_error * scale};
    const math::Vec3 difference = witnesses.point_a - witnesses.point_b;
    const double geometric_error = feature.uncertainty / scale + arithmetic_error;
    const double bound_error = result.uncertainty / scale + arithmetic_error;
    const double depth = feature.face_offset / scale;
    if (!std::isfinite(geometric_error) || !std::isfinite(bound_error) || !std::isfinite(witnesses.uncertainty) ||
        !finite(witnesses.point_a) || !finite(witnesses.point_b) || !finite(difference) ||
        math::length(difference / scale - w) > geometric_error ||
        math::length(w - feature.closest_point / scale) > geometric_error ||
        math::length(feature.closest_point / scale - feature.normal * depth) > geometric_error ||
        math::length(difference / scale - feature.normal * depth) > geometric_error ||
        depth < result.lower_bound / scale - bound_error || depth > result.upper_bound / scale + bound_error) {
        return std::nullopt;
    }
    return witnesses;
}

} // namespace physics::geometry::detail
