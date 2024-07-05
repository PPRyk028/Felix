#include "geometry/epa_expand.h"
#include "geometry/epa_witness.h"
#include "geometry/epa_hull.h"
#include "geometry/epa_seed.h"
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <string_view>

namespace {
std::size_t allocations = 0;
}
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BURO_TEST_ASAN
#endif
#endif
#ifndef BURO_TEST_ASAN
void *operator new(std::size_t size) {
    ++allocations;
    if (void *p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}
void *operator new[](std::size_t size) {
    return ::operator new(size);
}
void operator delete(void *p) noexcept {
    std::free(p);
}
void operator delete[](void *p) noexcept {
    std::free(p);
}
void operator delete(void *p, std::size_t) noexcept {
    std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
    std::free(p);
}
#endif

using namespace physics::geometry::detail;
using namespace physics::geometry;
using namespace physics::math;

namespace {
int checks = 0, failures = 0;
void check(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

EPAResult fixture(std::array<double, 3> weights, double scale) {
    EPAResult result;
    result.status = EPAStatus::Converged;
    result.lower_bound = (2.0 - 1e-10) * scale;
    result.upper_bound = (2.0 + 1e-10) * scale;
    result.normal_separation_upper_bound = (2.0 + 2e-10) * scale;
    result.uncertainty = 1e-11 * scale;
    EPAFeature feature;
    feature.face_offset = 2.0 * scale;
    feature.normal = {1.0, 0.0, 0.0};
    feature.closest_point = {2.0 * scale, 0.0, 0.0};
    feature.weights = weights;
    feature.uncertainty = 1e-11 * scale;
    result.feature = feature;
    // Known plane triangle, translated in-plane so the supplied weights give
    // (2,0,0). Nontrivial individual witnesses still preserve a-b=w.
    const std::array<Vec3, 3> triangle{Vec3{2.0, -1.0, -1.0}, Vec3{2.0, 2.0, -1.0}, Vec3{2.0, -1.0, 2.0}};
    Vec3 center{};
    for (int i = 0; i < 3; ++i) {
        center = center + triangle[i] * weights[i];
    }
    const Vec3 translation{0.0, center.y, center.z};
    for (int i = 0; i < 3; ++i) {
        const Vec3 w = (triangle[i] - translation) * scale;
        const Vec3 b = Vec3{0.25 + i, -0.5, 0.75 - i} * scale;
        result.supports[i] = {b + w, b, w};
    }
    return result;
}

void reconstruction_tests() {
    for (double scale : {1e-100, 1.0, 1e100}) {
        for (auto weights : {std::array<double, 3>{0.2, 0.3, 0.5}, std::array<double, 3>{0.0, 0.4, 0.6},
                             std::array<double, 3>{1.0, 0.0, 0.0}}) {
            const auto result = fixture(weights, scale);
            const auto witnesses = reconstruct_epa_witnesses(result);
            check(witnesses.has_value(), "interior, edge and vertex weights reconstruct across scales");
            if (witnesses) {
                check(length((witnesses->point_a - witnesses->point_b) / scale - Vec3{2.0, 0.0, 0.0}) < 1e-13,
                      "witness difference is known closest point and depth times normal");
                Vec3 expected_a{}, expected_b{};
                for (int i = 0; i < 3; ++i) {
                    expected_a = expected_a + result.supports[i].a / scale * weights[i];
                    expected_b = expected_b + result.supports[i].b / scale * weights[i];
                }
                check(length(witnesses->point_a / scale - expected_a) < 1e-13 &&
                          length(witnesses->point_b / scale - expected_b) < 1e-13,
                      "original weights are used without clamping");
            }
        }
    }
    const auto good = fixture({0.2, 0.3, 0.5}, 1.0);
    auto bad = good;
    bad.status = EPAStatus::NoConvergence;
    check(!reconstruct_epa_witnesses(bad), "nonconverged input fails");
    bad = good;
    bad.feature.reset();
    check(!reconstruct_epa_witnesses(bad), "missing feature fails");
    bad = good;
    bad.supports[0].a.x = std::numeric_limits<double>::infinity();
    check(!reconstruct_epa_witnesses(bad), "nonfinite witness fails");
    bad = good;
    bad.supports[0].w.x += 0.1;
    check(!reconstruct_epa_witnesses(bad), "inconsistent support identity fails");
    bad = good;
    bad.feature->weights[0] = std::numeric_limits<double>::quiet_NaN();
    check(!reconstruct_epa_witnesses(bad), "NaN weight fails");
    bad = good;
    bad.feature->weights = {-0.1, 0.6, 0.5};
    check(!reconstruct_epa_witnesses(bad), "materially negative weight fails");
    bad = good;
    bad.feature->weights[0] += 0.1;
    check(!reconstruct_epa_witnesses(bad), "incorrect weight sum fails");
    bad = good;
    bad.feature->normal.x = 1.01;
    check(!reconstruct_epa_witnesses(bad), "nonunit normal fails");
    bad = good;
    bad.feature->closest_point.y = 0.1;
    check(!reconstruct_epa_witnesses(bad), "inconsistent closest point fails");
    for (double offset : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
        bad = good;
        bad.feature->face_offset = offset;
        check(!reconstruct_epa_witnesses(bad), "invalid face offset fails");
    }
    bad = good;
    bad.lower_bound = 3.0;
    bad.upper_bound = 4.0;
    check(!reconstruct_epa_witnesses(bad), "contradictory feature and bounds fail");
    bad = good;
    bad.lower_bound = 3.0;
    check(!reconstruct_epa_witnesses(bad), "reversed bounds fail");
    bad = good;
    bad.uncertainty = std::numeric_limits<double>::quiet_NaN();
    check(!reconstruct_epa_witnesses(bad), "invalid uncertainty fails");
    bad = good;
    bad.normal_separation_upper_bound = 1.0;
    check(!reconstruct_epa_witnesses(bad), "directional bound cannot undercut historical best upper bound");
    // A harmless rounded weight and a face estimate slightly outside historical
    // bounds must use uncertainty, never arbitrary clamps or strict identities.
    auto rounded = fixture({-std::numeric_limits<double>::epsilon(), 0.5, 0.5}, 1.0);
    rounded.lower_bound = 2.0 + 1e-12;
    check(reconstruct_epa_witnesses(rounded).has_value(),
          "rounding-scale negative weights and justified interval discrepancy are accepted");
    bad = good;
    for (auto &support : bad.supports) {
        support.a.y += 2.0;
        support.b.y += 2.0;
    }
    const auto translated = reconstruct_epa_witnesses(bad);
    const auto original = reconstruct_epa_witnesses(good);
    check(translated && original && length(translated->point_a - original->point_a - Vec3{0.0, 2.0, 0.0}) < 1e-13,
          "different valid individual witnesses preserve the same Minkowski point");
}

void directional_bound_tests() {
    const ConvexShape a = Box{{1.2, 0.8, 0.6}}, b = Capsule{0.7, 1.0};
    const Transform relative{{0.44144056259876097, -0.68732773166602823, -0.099616948858083254},
                             {0.99990266739901879, 0.0033298625384499507, 0.0077696792563832192, 0.011099541794833171}};
    const auto gjk = gjk_distance(a, b, relative);
    const auto seed = build_epa_seed(a, b, relative, gjk);
    check(seed.seed.has_value(), "directional bound regression has a verified seed");
    if (!seed.seed) {
        return;
    }
    EPAWorkspace workspace;
    EPAOptions options;
    options.max_support_queries = 11;
    const auto result = expand_epa(workspace, *seed.seed, a, b, relative, options);
    check(result.status == EPAStatus::Converged && result.feature && result.support_queries == 11,
          "retaining final directional bound adds no query to baseline eleven-query convergence");
    if (!result.feature) {
        return;
    }
    const auto support = support_minkowski(a, b, relative, result.feature->normal);
    const double scale = std::max(workspace.scale, point_scale(support));
    const double error = std::max(result.feature->uncertainty, 4.0 * position_error * scale);
    const double expected = dot(result.feature->normal, support.w / scale) * scale + error;
    check(result.normal_separation_upper_bound == expected,
          "retained directional upper bound is exactly the final padded query value");
    check(result.normal_separation_upper_bound - result.upper_bound > 0.0008 &&
              std::abs(result.upper_bound - 1.2137687947114655) < 1e-11 &&
              std::abs(result.lower_bound - 1.2050406933142654) < 1e-11,
          "historical bounds retain baseline values and differ measurably from final direction");
    check(reconstruct_epa_witnesses(result).has_value(), "actual converged feature reconstructs consistently");
    options.max_support_queries = 10;
    const auto exhausted = expand_epa(workspace, *seed.seed, a, b, relative, options);
    check(exhausted.status == EPAStatus::NoConvergence && !exhausted.feature &&
              std::isnan(exhausted.normal_separation_upper_bound),
          "failure has no certified directional bound");
}
} // namespace

int main() {
#ifdef BURO_TEST_ASAN
    std::cout << "ASan owns allocation operators; allocation audit runs in ordinary/UBSan builds.\n";
#endif
    const auto before = allocations;
    reconstruction_tests();
    const auto after = allocations;
    check(before == after, "pure witness reconstruction performs no heap allocation");
    directional_bound_tests();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
