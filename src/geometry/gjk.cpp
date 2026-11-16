#include "physics/geometry/gjk.h"

#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <variant>

namespace physics::geometry {
namespace {

using math::Vec3;

// Coordinates are rescaled by their largest absolute component before simplex
// geometry. 128 eps bounds accumulated roundoff in these small fixed-size
// calculations; it is dimensionless, not a physical length cutoff.
constexpr double geometric_relative = 128.0 * std::numeric_limits<double>::epsilon();

bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double max_component(Vec3 v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

double shape_scale(const Sphere& shape) { return shape.radius(); }
double shape_scale(const Box& shape) { return max_component(shape.half_extents()); }
double shape_scale(const Capsule& shape) { return shape.radius() + shape.half_length(); }
double shape_scale(const ConvexShape& shape) {
    return std::visit([](const auto& value) { return shape_scale(value); }, shape);
}

bool finite(const SupportPoint& point) {
    return finite(point.a) && finite(point.b) && finite(point.w);
}

} // namespace

std::optional<SimplexClosest> reduce_simplex(GJKSimplex& simplex) {
    if (simplex.count < 1 || simplex.count > 4) {
        return std::nullopt;
    }
    double scale = 0.0;
    for (int i = 0; i < simplex.count; ++i) {
        if (!finite(simplex.vertices[i].w)) {
            return std::nullopt;
        }
        scale = std::max(scale, max_component(simplex.vertices[i].w));
    }
    std::array<Vec3, 4> p{};
    if (scale != 0.0) {
        for (int i = 0; i < simplex.count; ++i) {
            p[i] = simplex.vertices[i].w / scale;
        }
    }

    std::array<double, 4> best_weights{1.0, 0.0, 0.0, 0.0};
    Vec3 best_point = p[0];
    double best_distance = math::length(best_point);
    const auto consider = [&](const std::array<double, 4>& weights) {
        Vec3 point{};
        for (int i = 0; i < simplex.count; ++i) {
            point = point + p[i] * weights[i];
        }
        const double distance = math::length(point);
        if (distance < best_distance) {
            best_distance = distance;
            best_point = point;
            best_weights = weights;
        }
    };

    // Vertices first; exact ties retain the earliest feature.
    for (int i = 1; i < simplex.count; ++i) {
        std::array<double, 4> weights{};
        weights[i] = 1.0;
        consider(weights);
    }
    for (int i = 0; i < simplex.count; ++i) {
        for (int j = i + 1; j < simplex.count; ++j) {
            const Vec3 edge = p[j] - p[i];
            const double edge_length = math::length(edge);
            if (edge_length == 0.0) {
                continue;
            }
            // Compare projection lengths before division, avoiding squared-edge
            // underflow and an overflowing unclamped segment parameter.
            const double projection = -math::dot(p[i], edge / edge_length);
            if (projection <= 0.0 || projection >= edge_length) {
                continue; // Endpoint candidates have already been considered.
            }
            const double t = projection / edge_length;
            std::array<double, 4> weights{};
            weights[i] = 1.0 - t;
            weights[j] = t;
            consider(weights);
        }
    }
    for (int i = 0; i < simplex.count; ++i) {
        for (int j = i + 1; j < simplex.count; ++j) {
            for (int k = j + 1; k < simplex.count; ++k) {
                const Vec3 ab = p[j] - p[i], ac = p[k] - p[i];
                const double edge_scale = std::max(math::length(ab), math::length(ac));
                const Vec3 normal = math::cross(ab, ac);
                if (edge_scale <= geometric_relative ||
                    math::length(normal) <= geometric_relative * edge_scale * edge_scale) {
                    continue; // Numerically thin faces reduce to edges/vertices.
                }
                const double denominator = math::dot(normal, normal);
                const double u = math::dot(math::cross(-p[i], ac), normal) / denominator;
                const double v = math::dot(math::cross(ab, -p[i]), normal) / denominator;
                const double w = 1.0 - u - v;
                if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
                    std::array<double, 4> weights{};
                    weights[i] = w;
                    weights[j] = u;
                    weights[k] = v;
                    consider(weights);
                }
            }
        }
    }

    bool enclosed = false;
    if (simplex.count == 4) {
        const Vec3 ab = p[1] - p[0], ac = p[2] - p[0], ad = p[3] - p[0];
        const double determinant = math::dot(ab, math::cross(ac, ad));
        // Eight times the base roundoff budget covers the expanded scalar
        // triple products on coordinates bounded by one and differences by two.
        // This is a volume tolerance (scale^3 in original length units).
        constexpr double volume_error = 8.0 * geometric_relative;
        if (std::abs(determinant) > volume_error) {
            std::array<double, 4> weights{};
            weights[1] = math::dot(-p[0], math::cross(ac, ad)) / determinant;
            weights[2] = math::dot(ab, math::cross(-p[0], ad)) / determinant;
            weights[3] = math::dot(ab, math::cross(ac, -p[0])) / determinant;
            weights[0] = 1.0 - weights[1] - weights[2] - weights[3];
            const double margin = volume_error / std::abs(determinant);
            enclosed = std::all_of(weights.begin(), weights.end(),
                                   [margin](double weight) { return weight > margin; });
            if (enclosed) {
                best_weights = weights;
                best_point = {};
                for (int i = 0; i < 4; ++i) {
                    best_point = best_point + p[i] * weights[i];
                }
            }
        }
    }

    const Vec3 closest = best_point * scale;
    if (!finite(closest)) {
        return std::nullopt;
    }
    GJKSimplex reduced;
    for (int i = 0; i < simplex.count; ++i) {
        if (best_weights[i] > 0.0) {
            reduced.vertices[reduced.count] = simplex.vertices[i];
            reduced.weights[reduced.count] = best_weights[i];
            ++reduced.count;
        }
    }
    simplex = reduced;
    return SimplexClosest{closest, enclosed};
}

GJKResult gjk_distance(const ConvexShape& a, const ConvexShape& b,
                       const math::Transform& b_to_a, const GJKOptions& options) {
    GJKResult result;
    const auto numerical_failure = [&result] {
        result.status = GJKStatus::NumericalFailure;
        result.distance = result.lower_bound = result.upper_bound = std::numeric_limits<double>::quiet_NaN();
        result.normal.reset();
        return result;
    };
    const auto valid_tolerance = [](double value) { return std::isfinite(value) && value >= 0.0; };
    if (!valid_tolerance(options.absolute_distance_tolerance) ||
        !valid_tolerance(options.relative_distance_tolerance) ||
        !valid_tolerance(options.absolute_proximity_tolerance) ||
        !valid_tolerance(options.relative_proximity_tolerance) || options.max_iterations < 0 ||
        !finite(b_to_a.translation) || !std::isfinite(b_to_a.rotation.w) ||
        !std::isfinite(b_to_a.rotation.x) || !std::isfinite(b_to_a.rotation.y) ||
        !std::isfinite(b_to_a.rotation.z)) {
        return numerical_failure();
    }
    if (options.max_iterations == 0) {
        return result;
    }

    const double scale = std::max({shape_scale(a), shape_scale(b), max_component(b_to_a.translation)});
    // 256 eps times geometric scale covers support rotation, four-point witness
    // reconstruction, and bound dot products. This is a length error allowance,
    // distinct from requested accuracy and the near-zero proximity threshold.
    const double roundoff = 2.0 * geometric_relative * scale;
    const double proximity = options.absolute_proximity_tolerance + options.relative_proximity_tolerance * scale;
    if (!(roundoff > 0.0) || !std::isfinite(proximity)) {
        return numerical_failure(); // Error budget itself must be representable.
    }
    Vec3 direction = b_to_a.translation;
    if (max_component(direction) == 0.0) {
        direction = {1.0, 0.0, 0.0};
    }
    result.simplex.vertices[0] = support_minkowski(a, b, b_to_a, direction);
    result.simplex.count = 1;
    result.iterations = 1;
    if (!finite(result.simplex.vertices[0])) {
        return numerical_failure();
    }
    result.lower_bound = 0.0;
    double previous_upper = std::numeric_limits<double>::infinity();
    int stagnant_steps = 0;

    for (;;) {
        const auto closest = reduce_simplex(result.simplex);
        if (!closest) {
            return numerical_failure();
        }
        result.point_a = {};
        result.point_b = {};
        for (int i = 0; i < result.simplex.count; ++i) {
            result.point_a = result.point_a + result.simplex.vertices[i].a * result.simplex.weights[i];
            result.point_b = result.point_b + result.simplex.vertices[i].b * result.simplex.weights[i];
        }
        const Vec3 separation = result.point_b - result.point_a;
        const double upper = math::length(closest->point);
        result.distance = math::length(separation);
        result.upper_bound = std::max(upper, result.distance) + roundoff;
        if (!finite(result.point_a) || !finite(result.point_b) || !std::isfinite(result.upper_bound) ||
            math::length(separation + closest->point) > roundoff || result.lower_bound > result.upper_bound) {
            return numerical_failure();
        }
        if (closest->origin_enclosed) {
            if (result.lower_bound > 0.0) {
                return numerical_failure(); // Positive distance contradicts enclosure.
            }
            result.status = GJKStatus::OriginEnclosed;
            result.distance = result.lower_bound = result.upper_bound = 0.0;
            return result;
        }
        if (result.upper_bound <= proximity) {
            result.status = GJKStatus::WithinTolerance;
            result.distance = 0.0;
            return result;
        }
        if (upper == 0.0 || result.iterations >= options.max_iterations) {
            return result;
        }
        if (previous_upper - upper <= roundoff) {
            ++stagnant_steps;
        } else {
            stagnant_steps = 0;
        }
        previous_upper = upper;

        direction = -closest->point / upper;
        const SupportPoint next = support_minkowski(a, b, b_to_a, direction);
        ++result.iterations;
        if (!finite(next)) {
            return numerical_failure();
        }
        // Scaling the dot product avoids overflowing an intermediate sum.
        const double plane_distance = -math::dot(direction, next.w / scale) * scale;
        if (!std::isfinite(plane_distance)) {
            return numerical_failure();
        }
        result.lower_bound = std::max(result.lower_bound, std::max(0.0, plane_distance - roundoff));
        if (result.lower_bound > result.upper_bound) {
            return numerical_failure(); // Never clamp contradictory bounds into success.
        }
        // Accuracy is relative to distance, plus an explicit length tolerance
        // and a four-roundoff floor for unavoidable geometric rounding.
        const double accuracy = options.absolute_distance_tolerance +
                                options.relative_distance_tolerance * result.upper_bound + 4.0 * roundoff;
        if (!std::isfinite(accuracy)) {
            return numerical_failure();
        }
        if (result.lower_bound > proximity && result.upper_bound - result.lower_bound <= accuracy && result.distance > 0.0) {
            result.status = GJKStatus::Separated;
            result.normal = separation / result.distance;
            return result;
        }

        bool duplicate = false;
        for (int i = 0; i < result.simplex.count; ++i) {
            if (math::length(next.w / scale - result.simplex.vertices[i].w / scale) <= geometric_relative) {
                duplicate = true;
                break;
            }
        }
        // Allow one full simplex capacity of stalls for alternate feature
        // choices. A duplicate/stall is failure unless bounds already converged.
        if (duplicate || stagnant_steps >= 4) {
            return result;
        }
        // A non-enclosing reduced simplex has at most three vertices.
        result.simplex.vertices[result.simplex.count++] = next;
    }
}

} // namespace physics::geometry
