#include "physics/geometry/epa.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"
#include "epa_expand.h"
#include "epa_seed.h"
#include "epa_witness.h"

#include <cmath>
#include <limits>
#include <optional>

namespace physics::geometry {
namespace {

bool valid_options(const PenetrationOptions &options) {
    const auto tolerance = [](double value) { return std::isfinite(value) && value >= 0.0; };
    return tolerance(options.gjk.absolute_distance_tolerance) && tolerance(options.gjk.relative_distance_tolerance) &&
           tolerance(options.gjk.absolute_proximity_tolerance) && tolerance(options.gjk.relative_proximity_tolerance) &&
           options.gjk.max_iterations >= 0 && options.seed_max_support_queries >= 0 && options.seed_max_vertices >= 0 &&
           options.seed_max_vertices <= detail::seed_vertex_capacity && options.seed_max_faces >= 0 &&
           options.seed_max_faces <= detail::seed_face_capacity && tolerance(options.absolute_tolerance) &&
           tolerance(options.relative_tolerance) && options.max_support_queries >= 0 && options.max_vertices >= 4 &&
           options.max_vertices <= std::numeric_limits<int>::max() / 2 && options.max_faces >= 4 &&
           options.max_faces <= std::numeric_limits<int>::max() / 3;
}

} // namespace

PenetrationResult epa_penetration(const ConvexShape &a, const ConvexShape &b, const math::Transform &b_to_a,
                                  const PenetrationOptions &options) {
    if (!valid_options(options)) {
        return {PenetrationStatus::InvalidOptions, PenetrationStage::Input, std::nullopt};
    }
    const GJKResult gjk = gjk_distance(a, b, b_to_a, options.gjk);
    switch (gjk.status) {
    case GJKStatus::Separated:
        return {PenetrationStatus::Separated, PenetrationStage::GJK, std::nullopt};
    case GJKStatus::NoConvergence:
        return {PenetrationStatus::NoConvergence, PenetrationStage::GJK, std::nullopt};
    case GJKStatus::NumericalFailure:
        return {PenetrationStatus::NumericalFailure, PenetrationStage::GJK, std::nullopt};
    case GJKStatus::WithinTolerance:
    case GJKStatus::OriginEnclosed:
        break;
    }
    const detail::SeedLimits seed_limits{options.seed_max_support_queries, options.seed_max_vertices,
                                         options.seed_max_faces};
    const detail::SeedResult seed = detail::build_epa_seed(a, b, b_to_a, gjk, seed_limits);
    switch (seed.status) {
    case detail::SeedStatus::NoEnclosingSeed:
        return {PenetrationStatus::NoEnclosingSeed, PenetrationStage::Seed, std::nullopt};
    case detail::SeedStatus::NoConvergence:
        return {PenetrationStatus::NoConvergence, PenetrationStage::Seed, std::nullopt};
    case detail::SeedStatus::CapacityExceeded:
        return {PenetrationStatus::CapacityExceeded, PenetrationStage::Seed, std::nullopt};
    case detail::SeedStatus::NumericalFailure:
        return {PenetrationStatus::NumericalFailure, PenetrationStage::Seed, std::nullopt};
    case detail::SeedStatus::IneligibleGJK:
        return {PenetrationStatus::InvalidStageContract, PenetrationStage::Seed, std::nullopt};
    case detail::SeedStatus::Success:
        break;
    }
    if (!seed.seed) {
        return {PenetrationStatus::InvalidStageContract, PenetrationStage::Seed, std::nullopt};
    }
    detail::EPAWorkspace workspace{options.max_vertices, options.max_faces};
    const detail::EPAOptions expansion_options{options.absolute_tolerance, options.relative_tolerance,
                                               options.max_support_queries, options.max_vertices, options.max_faces};
    const detail::EPAResult expanded = detail::expand_epa(workspace, *seed.seed, a, b, b_to_a, expansion_options);
    switch (expanded.status) {
    case detail::EPAStatus::NoConvergence:
        return {PenetrationStatus::NoConvergence, PenetrationStage::Expansion, std::nullopt};
    case detail::EPAStatus::CapacityExceeded:
        return {PenetrationStatus::CapacityExceeded, PenetrationStage::Expansion, std::nullopt};
    case detail::EPAStatus::NumericalFailure:
        return {PenetrationStatus::NumericalFailure, PenetrationStage::Expansion, std::nullopt};
    case detail::EPAStatus::InvalidSeed:
        return {PenetrationStatus::InvalidSeed, PenetrationStage::Expansion, std::nullopt};
    case detail::EPAStatus::InvalidOptions:
        return {PenetrationStatus::InvalidStageContract, PenetrationStage::Expansion, std::nullopt};
    case detail::EPAStatus::Converged:
        break;
    }
    const auto witnesses = detail::reconstruct_epa_witnesses(expanded);
    if (!witnesses) {
        return {PenetrationStatus::NumericalFailure, PenetrationStage::Reconstruction, std::nullopt};
    }
    const auto &feature = *expanded.feature;
    const PenetrationGeometry geometry{feature.normal,
                                       witnesses->point_a,
                                       witnesses->point_b,
                                       feature.face_offset,
                                       expanded.lower_bound,
                                       expanded.upper_bound,
                                       expanded.normal_separation_upper_bound,
                                       witnesses->uncertainty};
    return {PenetrationStatus::Penetrating, PenetrationStage::Reconstruction, geometry};
}

} // namespace physics::geometry
