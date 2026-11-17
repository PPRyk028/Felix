#include "geometry/epa_seed.h"

#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/geometry/support.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

using namespace physics::math;
using namespace physics::geometry;
using namespace physics::geometry::detail;

namespace {

int checks = 0;
int failures = 0;

void check(bool condition, std::string_view description) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << description << '\n';
    }
}

bool near(double a, double b, double tolerance = 1e-12) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance;
}

bool near(Vec3 a, Vec3 b, double tolerance = 1e-12) {
    return near(a.x, b.x, tolerance) && near(a.y, b.y, tolerance) && near(a.z, b.z, tolerance);
}

std::vector<SupportPoint> points(std::initializer_list<Vec3> positions) {
    std::vector<SupportPoint> result;
    for (Vec3 p : positions) {
        result.push_back({p, {}, p});
    }
    return result;
}

bool same_hull(const SeedHull& a, const SeedHull& b) {
    const auto equal = [](Vec3 u, Vec3 v) { return u.x == v.x && u.y == v.y && u.z == v.z; };
    if (a.vertex_count != b.vertex_count || a.face_count != b.face_count || a.scale != b.scale || !equal(a.interior, b.interior)) {
        return false;
    }
    for (int i = 0; i < a.vertex_count; ++i) {
        if (!equal(a.vertices[i].a, b.vertices[i].a) || !equal(a.vertices[i].b, b.vertices[i].b) || !equal(a.vertices[i].w, b.vertices[i].w)) {
            return false;
        }
    }
    for (int i = 0; i < a.face_count; ++i) {
        if (a.faces[i].vertices != b.faces[i].vertices || !equal(a.faces[i].normal, b.faces[i].normal) || a.faces[i].offset != b.faces[i].offset) {
            return false;
        }
    }
    return true;
}

// Independent topology test uses associative edge counts rather than the
// implementation's nested neighbor scans; allocation is confined to tests.
void independent_hull(const SeedHull& hull, bool enclosing) {
    check(hull.vertex_count >= 4 && hull.face_count >= 4, "three-dimensional hull sizes");
    std::map<std::pair<int, int>, int> edges;
    for (int i = 0; i < hull.vertex_count; ++i) {
        const auto& p = hull.vertices[i];
        check(near(p.a / hull.scale - p.b / hull.scale, p.w / hull.scale), "vertex witness preservation");
        for (int j = 0; j < i; ++j) {
            check(length(p.w / hull.scale - hull.vertices[j].w / hull.scale) > 64.0 * std::numeric_limits<double>::epsilon(),
                  "active hull vertices are geometrically distinct");
        }
    }
    for (int i = 0; i < hull.face_count; ++i) {
        const auto& face = hull.faces[i];
        bool indices_valid = true;
        for (int index : face.vertices) {
            indices_valid = indices_valid && index >= 0 && index < hull.vertex_count;
        }
        check(indices_valid, "face indices are valid");
        if (!indices_valid) {
            return;
        }
        const Vec3 a = hull.vertices[face.vertices[0]].w / hull.scale;
        const Vec3 b = hull.vertices[face.vertices[1]].w / hull.scale;
        const Vec3 c = hull.vertices[face.vertices[2]].w / hull.scale;
        const Vec3 cross_product = cross(b - a, c - a);
        const double area = length(cross_product);
        check(area > 0.0 && std::isfinite(area), "face area is nonzero and finite");
        const Vec3 normal = cross_product / area;
        const double h = dot(normal, a);
        check(near(normal, face.normal) && near(length(face.normal), 1.0), "winding and stored unit normal agree");
        check(near(h, face.offset / hull.scale), "signed face offset matches vertices");
        check(dot(normal, hull.interior / hull.scale - a) < 0.0, "tetrahedron reference stays strictly inward");
        if (enclosing) {
            check(h > 64.0 * std::numeric_limits<double>::epsilon(), "origin is strictly inside every face");
        }
        for (int j = 0; j < hull.vertex_count; ++j) {
            check(dot(normal, hull.vertices[j].w / hull.scale - a) <= 1e-11,
                  "all vertices satisfy every outward supporting plane");
        }
        for (int e = 0; e < 3; ++e) {
            ++edges[{face.vertices[e], face.vertices[(e + 1) % 3]}];
        }
    }
    for (const auto& [edge, count] : edges) {
        const auto reverse = edges.find({edge.second, edge.first});
        check(count == 1 && reverse != edges.end() && reverse->second == 1, "each edge has exactly two oppositely oriented incident faces");
    }
    check(hull.vertex_count - static_cast<int>(edges.size() / 2) + hull.face_count == 2, "Euler characteristic is a closed convex sphere");
    std::vector<bool> visited(static_cast<std::size_t>(hull.face_count));
    std::vector<int> queue{0};
    visited[0] = true;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        for (int f = 0; f < hull.face_count; ++f) {
            int common = 0;
            for (int a : hull.faces[queue[i]].vertices) {
                for (int b : hull.faces[f].vertices) {
                    common += a == b ? 1 : 0;
                }
            }
            if (!visited[f] && common == 2) {
                visited[f] = true;
                queue.push_back(f);
            }
        }
    }
    check(static_cast<int>(queue.size()) == hull.face_count, "face graph is connected");
}

void test_initial_tetrahedra() {
    auto enclosing = points({{2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 6.0}, {-1.0, -1.0, -1.0}});
    SeedHull hull;
    check(make_seed_tetrahedron(enclosing, hull) == SeedStatus::Success, "independent initial tetrahedron construction");
    check(validate_seed_hull(hull, true), "initial tetrahedron strictly encloses origin");
    independent_hull(hull, true);
    auto outside = enclosing;
    for (auto& point : outside) {
        point.a = point.a + Vec3{8.0, 2.0, 1.0};
        point.w = point.a;
    }
    check(make_seed_tetrahedron(outside, hull) == SeedStatus::Success, "non-enclosing tetrahedron is a valid starting hull");
    check(validate_seed_hull(hull, false) && !validate_seed_hull(hull, true), "reference point and Minkowski origin are distinct roles");
    independent_hull(hull, false);
    const SeedHull original = hull;
    auto flat = points({{1.0, 0.0, 1.0}, {-1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {0.0, -1.0, 1.0}});
    check(make_seed_tetrahedron(flat, hull) == SeedStatus::NoEnclosingSeed && same_hull(hull, original), "coplanar input fails transactionally");
    auto duplicate = points({{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}});
    check(make_seed_tetrahedron(duplicate, hull) == SeedStatus::NoEnclosingSeed && same_hull(hull, original), "duplicate candidates do not create volume");
    auto thin = flat;
    thin[3].a.z += 1e-15;
    thin[3].w = thin[3].a;
    check(make_seed_tetrahedron(thin, hull) == SeedStatus::NoEnclosingSeed && same_hull(hull, original), "uncertain volume is not a valid tetrahedron");
    auto invalid = enclosing;
    invalid[0].a.x = std::numeric_limits<double>::infinity();
    check(make_seed_tetrahedron(invalid, hull) == SeedStatus::NumericalFailure && same_hull(hull, original), "nonfinite candidate fails without mutation");
    invalid = enclosing;
    invalid[0].b.x = 1.0;
    check(make_seed_tetrahedron(invalid, hull) == SeedStatus::NumericalFailure, "inconsistent witnesses rejected");
    SeedLimits limits;
    limits.max_vertices = 3;
    check(make_seed_tetrahedron(enclosing, hull, limits) == SeedStatus::CapacityExceeded, "tetrahedron vertex capacity is explicit");
    for (double scale : {1e-100, 1e100}) {
        auto scaled = enclosing;
        for (auto& p : scaled) {
            p.a = p.a * scale;
            p.w = p.w * scale;
        }
        check(make_seed_tetrahedron(scaled, hull) == SeedStatus::Success, "scaled tetrahedron avoids raw determinant overflow and underflow");
        independent_hull(hull, true);
    }
    auto extra = points({{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {1.0, -1.0, -1.0}, {-1.0, 1.0, -1.0}, {-1.0, -1.0, 1.0}});
    check(make_seed_tetrahedron(extra, hull) == SeedStatus::Success, "tetrahedron search considers all bounded candidate combinations");
    bool kept_interior_candidate = false;
    for (int i = 0; i < hull.vertex_count; ++i) {
        kept_interior_candidate = kept_interior_candidate || length(hull.vertices[i].w) == 0.0;
    }
    check(!kept_interior_candidate, "largest-volume tetrahedron does not force an unsuitable first candidate");
}

void test_horizons() {
    std::array<SeedEdge, 3> good{{{0, 1}, {2, 0}, {1, 2}}};
    check(order_seed_horizon(good) && good[0].start == 0 && good[1].start == 1 && good[2].start == 2,
          "unordered directed horizon becomes one closed loop");
    const auto reject = [](std::vector<SeedEdge> edges) {
        const auto before = edges;
        check(!order_seed_horizon(edges), "malformed horizon rejected");
        bool unchanged = true;
        for (std::size_t i = 0; i < edges.size(); ++i) {
            unchanged = unchanged && edges[i].start == before[i].start && edges[i].end == before[i].end;
        }
        check(unchanged, "horizon ordering is transactional on failure");
    };
    reject({{0, 1}, {1, 2}, {2, 3}}); // Open chain.
    reject({{0, 1}, {0, 2}, {2, 0}, {1, 0}}); // Branch.
    reject({{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}}); // Two loops.
    reject({{0, 1}, {1, 2}, {2, 0}, {0, 1}}); // Duplicate directed edge.
    reject({{0, 0}, {1, 2}, {2, 1}}); // Degenerate edge.
    reject({{-1, 1}, {1, 2}, {2, -1}}); // Invalid index.
}

void test_hull_insertion() {
    const auto octahedron = points({{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
                                    {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}});
    // Independently check all 15 four-point subsets: none strictly encloses.
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            for (int k = j + 1; k < 6; ++k) {
                for (int l = k + 1; l < 6; ++l) {
                    GJKSimplex simplex;
                    simplex.count = 4;
                    simplex.vertices = {octahedron[i], octahedron[j], octahedron[k], octahedron[l]};
                    const auto closest = reduce_simplex(simplex);
                    check(closest && !closest->origin_enclosed, "no tetrahedron selected from octahedron vertices strictly encloses origin");
                }
            }
        }
    }
    SeedHull hull;
    check(make_seed_tetrahedron(octahedron, hull) == SeedStatus::Success, "choose non-enclosing tetrahedron from symmetric candidates");
    check(!validate_seed_hull(hull, true), "octahedral starting tetrahedron is not strict enclosure");
    for (const auto& p : octahedron) {
        const auto status = insert_seed_vertex(hull, p);
        check(status == SeedStatus::Success || status == SeedStatus::NoEnclosingSeed, "octahedron insertion or duplicate is explicit");
        independent_hull(hull, false);
    }
    check(hull.vertex_count == 6 && hull.face_count == 8 && validate_seed_hull(hull, true),
          "six-vertex octahedron is a valid strict enclosure without any enclosing four-point subset");
    independent_hull(hull, true);
    const SeedHull original = hull;
    check(insert_seed_vertex(hull, hull.vertices[0]) == SeedStatus::NoEnclosingSeed && same_hull(hull, original),
          "duplicate insertion is not progress or a fabricated success");
    check(insert_seed_vertex(hull, {{}, {}, {}}) == SeedStatus::NoEnclosingSeed && same_hull(hull, original),
          "interior point is insufficient progress and leaves hull unchanged");
    auto bad = hull;
    --bad.face_count;
    const SeedHull open_before = bad;
    check(!validate_seed_hull(bad, false) &&
          insert_seed_vertex(bad, {{2.0, 0.0, 0.0}, {}, {2.0, 0.0, 0.0}}) == SeedStatus::NumericalFailure && same_hull(bad, open_before),
          "open topology is rejected transactionally before horizon insertion");
    bad = hull;
    bad.faces[1] = bad.faces[0];
    check(!validate_seed_hull(bad, false), "duplicate faces and invalid edge multiplicities rejected");
    bad = hull;
    std::swap(bad.faces[0].vertices[0], bad.faces[0].vertices[1]);
    check(!validate_seed_hull(bad, false), "inconsistent winding rejected");
    bad = hull;
    bad.faces[0].vertices[0] = seed_vertex_capacity;
    check(!validate_seed_hull(bad, false), "out-of-range face vertex rejected");
    bad = hull;
    bad.faces[0].normal.x = std::numeric_limits<double>::quiet_NaN();
    check(!validate_seed_hull(bad, false), "nonfinite face geometry rejected");

    const auto tetrahedron = points({{1.0, 1.0, 1.0}, {1.0, -1.0, -1.0}, {-1.0, 1.0, -1.0}, {-1.0, -1.0, 1.0}});
    check(make_seed_tetrahedron(tetrahedron, hull) == SeedStatus::Success, "capacity fixture tetrahedron");
    const SeedHull before = hull;
    const SupportPoint new_point{{0.0, 0.0, 3.0}, {}, {0.0, 0.0, 3.0}};
    SeedLimits limits;
    limits.max_vertices = 4;
    check(insert_seed_vertex(hull, new_point, limits) == SeedStatus::CapacityExceeded && same_hull(hull, before), "vertex exhaustion preserves previous hull");
    limits = {};
    limits.max_faces = 4;
    check(insert_seed_vertex(hull, new_point, limits) == SeedStatus::CapacityExceeded && same_hull(hull, before), "face exhaustion preserves previous hull");
    check(insert_seed_vertex(hull, new_point) == SeedStatus::Success, "visible multi-face region replaced through closed horizon");
    independent_hull(hull, true);
    SeedHull repeat = before;
    check(insert_seed_vertex(repeat, new_point) == SeedStatus::Success && same_hull(repeat, hull), "hull insertion is deterministic");
    // Moving beyond one original extreme point makes that point interior.
    check(make_seed_tetrahedron(tetrahedron, hull) == SeedStatus::Success, "compaction fixture tetrahedron");
    check(insert_seed_vertex(hull, {{3.0, 3.0, 3.0}, {}, {3.0, 3.0, 3.0}}) == SeedStatus::Success && hull.vertex_count == 4,
          "obsolete interior vertices are retired and face indices remapped");
    independent_hull(hull, true);
}

Quat rotation(Vec3 axis, double angle) {
    const auto value = from_axis_angle(axis, angle);
    if (!value) {
        std::cerr << "FAIL: rotation fixture\n";
        std::exit(EXIT_FAILURE);
    }
    return *value;
}

bool contains(const Sphere& shape, Vec3 point) {
    return length(point / shape.radius()) <= 1.0 + 256.0 * std::numeric_limits<double>::epsilon();
}
bool contains(const Box& shape, Vec3 point) {
    const Vec3 h = shape.half_extents();
    constexpr double limit = 1.0 + 256.0 * std::numeric_limits<double>::epsilon();
    return std::abs(point.x / h.x) <= limit && std::abs(point.y / h.y) <= limit && std::abs(point.z / h.z) <= limit;
}
bool contains(const Capsule& shape, Vec3 point) {
    const double y = std::clamp(point.y, -shape.half_length(), shape.half_length());
    return length((point - Vec3{0.0, y, 0.0}) / shape.radius()) <= 1.0 + 256.0 * std::numeric_limits<double>::epsilon();
}
bool contains(const ConvexShape& shape, Vec3 point) {
    return std::visit([point](const auto& value) { return contains(value, point); }, shape);
}

void successful_seed(const SeedResult& result, const ConvexShape& a, const ConvexShape& b, const Transform& relative) {
    check(result.status == SeedStatus::Success && result.seed.has_value(), "clearly penetrating case produces certified seed");
    if (!result.seed) {
        std::cerr << "  seed status=" << static_cast<int>(result.status) << " queries=" << result.support_queries << '\n';
        return;
    }
    check(result.support_queries <= 64 && result.seed->vertex_count <= seed_vertex_capacity &&
          result.seed->face_count <= seed_face_capacity, "seed respects fixed capacities and query budget");
    independent_hull(*result.seed, true);
    for (int i = 0; i < result.seed->vertex_count; ++i) {
        const auto& point = result.seed->vertices[i];
        check(contains(a, point.a) && contains(b, transform_point(inverse(relative), point.b)),
              "retained witnesses belong to the original shapes in their own spaces");
    }
}

GJKResult controlled_gjk(const ConvexShape& a, const ConvexShape& b, const Transform& relative,
                         std::initializer_list<Vec3> directions, GJKStatus status = GJKStatus::WithinTolerance) {
    GJKResult result;
    result.status = status;
    result.distance = 0.0;
    for (Vec3 direction : directions) {
        const int i = result.simplex.count++;
        result.simplex.vertices[i] = support_minkowski(a, b, relative, direction);
    }
    // Seed construction deliberately does not depend on input barycentric
    // weights or a claimed distance. These controlled inputs use REAL support
    // points; WithinTolerance may be obtained with a large configured proximity.
    return result;
}

void test_initial_simplex_dimensions() {
    const ConvexShape sphere = Sphere{1.0};
    GJKOptions broad;
    broad.absolute_proximity_tolerance = 10.0;
    const auto one = gjk_distance(sphere, sphere, {}, broad);
    check(one.status == GJKStatus::WithinTolerance && one.simplex.count == 1, "real one-point GJK fixture with broad proximity tolerance");
    successful_seed(build_epa_seed(sphere, sphere, {}, one), sphere, sphere, {});
    const auto two = gjk_distance(sphere, sphere, {});
    check(two.simplex.count == 2, "coincident spheres provide a lower-dimensional zero-distance simplex");
    const auto segment_seed = build_epa_seed(sphere, sphere, {}, two);
    successful_seed(segment_seed, sphere, sphere, {});
    check(segment_seed.seed && segment_seed.seed->vertex_count > 4, "segment expansion supports a non-tetrahedral enclosing hull");
    const double sin120 = std::sqrt(3.0) * 0.5;
    const auto triangle = controlled_gjk(sphere, sphere, {}, {{1.0, 0.0, 0.0}, {-0.5, sin120, 0.0}, {-0.5, -sin120, 0.0}});
    successful_seed(build_epa_seed(sphere, sphere, {}, triangle), sphere, sphere, {});
    const auto tetrahedron = controlled_gjk(sphere, sphere, {}, {{1.0, 1.0, 1.0}, {1.0, -1.0, -1.0},
                                                               {-1.0, 1.0, -1.0}, {-1.0, -1.0, 1.0}}, GJKStatus::OriginEnclosed);
    SeedLimits no_queries;
    no_queries.max_support_queries = 0;
    const auto direct = build_epa_seed(sphere, sphere, {}, tetrahedron, no_queries);
    successful_seed(direct, sphere, sphere, {});
    check(direct.support_queries == 0 && direct.seed && direct.seed->vertex_count == 4, "existing enclosing tetrahedron is independently accepted without sampling");
    const auto outside = controlled_gjk(sphere, sphere, {}, {{1.0, 0.0, 0.0}, {1.0, 1.0, 0.0},
                                                           {1.0, 0.0, 1.0}, {1.0, -1.0, -1.0}});
    const auto expanded = build_epa_seed(sphere, sphere, {}, outside);
    successful_seed(expanded, sphere, sphere, {});
    check(expanded.support_queries > 0, "non-enclosing tetrahedron is expanded instead of rejected");
    const auto coplanar = controlled_gjk(sphere, sphere, {}, {{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0},
                                                            {0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}}, GJKStatus::OriginEnclosed);
    const auto repaired = build_epa_seed(sphere, sphere, {}, coplanar);
    successful_seed(repaired, sphere, sphere, {});
    check(repaired.support_queries > 0 && repaired.seed && repaired.seed->vertex_count == 6,
          "claimed OriginEnclosed with coplanar points is revalidated and expanded to octahedron");
    const auto duplicate = controlled_gjk(sphere, sphere, {}, {{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                                                             {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}});
    successful_seed(build_epa_seed(sphere, sphere, {}, duplicate), sphere, sphere, {});
    const auto collinear = controlled_gjk(sphere, sphere, {}, {{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {1.0, 1e-16, 0.0}});
    successful_seed(build_epa_seed(sphere, sphere, {}, collinear), sphere, sphere, {});
}

void test_symmetric_and_transformed_shapes() {
    const std::array<ConvexShape, 3> shapes{Sphere{1.0}, Box{{1.0, 1.5, 0.8}}, Capsule{0.7, 1.3}};
    for (const auto& shape : shapes) {
        const auto gjk = gjk_distance(shape, shape, {});
        const auto seed = build_epa_seed(shape, shape, {}, gjk);
        successful_seed(seed, shape, shape, {});
        const auto repeat = build_epa_seed(shape, shape, {}, gjk);
        check(repeat.status == seed.status && repeat.support_queries == seed.support_queries && seed.seed && repeat.seed &&
              same_hull(*seed.seed, *repeat.seed), "seed construction is deterministic");
    }
    const Transform shifted{{0.3, -0.2, 0.1}, {}};
    successful_seed(build_epa_seed(shapes[1], shapes[1], shifted, gjk_distance(shapes[1], shapes[1], shifted)), shapes[1], shapes[1], shifted);
    const Transform rotated{{0.2, 0.1, -0.3}, rotation({1.0, 2.0, -1.0}, 0.8)};
    successful_seed(build_epa_seed(shapes[1], shapes[1], rotated, gjk_distance(shapes[1], shapes[1], rotated)), shapes[1], shapes[1], rotated);
    const ConvexShape large = Sphere{3.0}, small = Sphere{0.5};
    successful_seed(build_epa_seed(large, small, shifted, gjk_distance(large, small, shifted)), large, small, shifted);
    for (double scale : {1e-100, 1e100}) {
        const ConvexShape a = Sphere{scale}, b = Sphere{0.7 * scale};
        const Transform relative{{0.2 * scale, -0.1 * scale, 0.05 * scale}, rotated.rotation};
        successful_seed(build_epa_seed(a, b, relative, gjk_distance(a, b, relative)), a, b, relative);
    }
}

void test_contact_and_failures() {
    const ConvexShape sphere = Sphere{1.0}, box = Box{{1.0, 1.0, 1.0}};
    GJKOptions broad;
    broad.absolute_proximity_tolerance = 10.0;
    const auto no_seed = [&](const ConvexShape& a, const ConvexShape& b, Transform relative) {
        const auto gjk = gjk_distance(a, b, relative, broad);
        check(gjk.status == GJKStatus::WithinTolerance, "contact test attempts an eligible seed rather than relying on GJK rejection");
        const auto result = build_epa_seed(a, b, relative, gjk);
        check(result.status != SeedStatus::Success && !result.seed, "touching or separated geometry never yields a certified seed");
    };
    no_seed(sphere, sphere, {{2.0, 0.0, 0.0}, {}});
    no_seed(box, box, {{2.0, 0.0, 0.0}, {}});
    no_seed(sphere, box, {{2.0, 0.0, 0.0}, {}});
    no_seed(sphere, sphere, {{2.0 + 1e-14, 0.0, 0.0}, {}});
    no_seed(box, box, {{2.0 + 1e-12, 0.0, 0.0}, {}});
    no_seed(sphere, sphere, {{3.0, 0.0, 0.0}, {}});
    const Transform shallow{{2.0 - 1e-5, 0.0, 0.0}, {}};
    successful_seed(build_epa_seed(sphere, sphere, shallow, gjk_distance(sphere, sphere, shallow)), sphere, sphere, shallow);
    const auto ambiguous = build_epa_seed(sphere, sphere, {{2.0 - 1e-14, 0.0, 0.0}, {}},
                                         gjk_distance(sphere, sphere, {{2.0 - 1e-14, 0.0, 0.0}, {}}));
    check(ambiguous.status != SeedStatus::Success && !ambiguous.seed, "numerically unresolved shallow overlap is not over-certified");
    auto input = gjk_distance(sphere, sphere, {}, broad);
    for (GJKStatus status : {GJKStatus::Separated, GJKStatus::NoConvergence, GJKStatus::NumericalFailure}) {
        input.status = status;
        const auto result = build_epa_seed(sphere, sphere, {}, input);
        check(result.status == SeedStatus::IneligibleGJK && result.support_queries == 0 && !result.seed, "ineligible GJK status is never penetration evidence");
    }
    input = gjk_distance(sphere, sphere, {}, broad);
    SeedLimits limits;
    limits.max_support_queries = 0;
    auto result = build_epa_seed(sphere, sphere, {}, input, limits);
    check(result.status == SeedStatus::NoConvergence && result.support_queries == 0 && !result.seed, "query exhaustion is explicit and exposes no partial seed");
    limits.max_support_queries = 1;
    result = build_epa_seed(sphere, sphere, {}, input, limits);
    check(result.status == SeedStatus::NoConvergence && result.support_queries == 1 && !result.seed, "partial candidate sampling obeys query limit");
    limits = {};
    limits.max_vertices = 4;
    result = build_epa_seed(sphere, sphere, {}, input, limits);
    check(result.status == SeedStatus::CapacityExceeded && !result.seed, "candidate workspace exhaustion is explicit");
    limits = {};
    limits.max_faces = 4;
    result = build_epa_seed(sphere, sphere, {}, input, limits);
    check(result.status == SeedStatus::CapacityExceeded && !result.seed, "hull face exhaustion is explicit");
    input.simplex.vertices[0].a.x = std::numeric_limits<double>::infinity();
    result = build_epa_seed(sphere, sphere, {}, input);
    check(result.status == SeedStatus::NumericalFailure && !result.seed, "invalid GJK witness is not accepted");
    input = gjk_distance(sphere, sphere, {}, broad);
    result = build_epa_seed(sphere, sphere, {{std::numeric_limits<double>::infinity(), 0.0, 0.0}, {}}, input);
    check(result.status == SeedStatus::NumericalFailure && !result.seed, "nonfinite relative transform is rejected");
}

void test_random_penetrating_cases() {
    std::mt19937_64 random{0x45504153454544};
    std::uniform_real_distribution<double> unit{-1.0, 1.0};
    int successes = 0, eligible = 0;
    std::array<int, 6> statuses{};
    constexpr int trials = 120;
    for (int trial = 0; trial < trials; ++trial) {
        const std::array<ConvexShape, 3> shapes{Sphere{1.0 + 0.2 * unit(random)},
            Box{{1.0 + 0.2 * unit(random), 1.2 + 0.2 * unit(random), 0.9 + 0.2 * unit(random)}},
            Capsule{0.8 + 0.1 * unit(random), 1.0 + 0.2 * unit(random)}};
        const auto& a = shapes[trial % 3];
        const auto& b = shapes[(trial / 3) % 3];
        const Transform relative{{0.2 * unit(random), 0.2 * unit(random), 0.2 * unit(random)},
            rotation({1.0 + unit(random), 0.5 + unit(random), 0.8}, unit(random))};
        // Every shape contains a radius >=0.7 ball, while center separation is
        // <=sqrt(3)*0.2. These cases penetrate by an independent analytic bound.
        GJKOptions options;
        if (trial % 2 == 0) {
            options.absolute_proximity_tolerance = 10.0; // Force low-dimensional starts in half the cases.
        }
        const auto gjk = gjk_distance(a, b, relative, options);
        eligible += gjk.status == GJKStatus::WithinTolerance || gjk.status == GJKStatus::OriginEnclosed ? 1 : 0;
        const auto result = build_epa_seed(a, b, relative, gjk);
        ++statuses[static_cast<int>(result.status)];
        check(result.support_queries <= 64 && (result.status == SeedStatus::Success) == result.seed.has_value(), "random failure never exposes certified partial geometry");
        if (result.status == SeedStatus::Success) {
            ++successes;
            successful_seed(result, a, b, relative);
        }
    }
    std::cout << "Guaranteed-penetrating random cases: " << successes << '/' << trials << " seeds, " << eligible << " eligible GJK results; statuses:";
    for (int count : statuses) {
        std::cout << ' ' << count;
    }
    std::cout << '\n';
    check(eligible >= 118 && successes >= 114, "well-conditioned penetrating cases have at least 95% seed success, not universal failure");
}

void test_random_nonpenetrating_cases() {
    std::mt19937_64 random{0x544f554348};
    std::uniform_real_distribution<double> unit{-1.0, 1.0};
    GJKOptions broad;
    broad.absolute_proximity_tolerance = 100.0;
    for (int trial = 0; trial < 40; ++trial) {
        const double ra = 0.8 + 0.2 * unit(random), rb = 1.1 + 0.2 * unit(random);
        const auto direction = normalized(Vec3{1.0 + unit(random), 0.8 + unit(random), 0.7});
        if (!direction) {
            std::exit(EXIT_FAILURE);
        }
        const ConvexShape a = Sphere{ra}, b = Sphere{rb};
        for (double gap : {0.0, 1e-14, 1e-9}) {
            const Transform relative{*direction * (ra + rb + gap), rotation({0.4, 1.0, -0.3}, unit(random))};
            const auto input = gjk_distance(a, b, relative, broad);
            const auto result = build_epa_seed(a, b, relative, input);
            check(input.status == GJKStatus::WithinTolerance && result.status != SeedStatus::Success && !result.seed,
                  "random exact/near sphere contact never fabricates strict enclosure");
        }
        const Quat orientation = rotation({0.6, 1.0, -0.4}, unit(random));
        const Vec3 direction_b = rotate(conjugate(orientation), {-1.0, 0.0, 0.0});
        const Vec3 h{0.5, 0.7, 0.9};
        // Independent separating-axis reference: the rotated B box's leftmost
        // X coordinate equals A's right face, or exceeds it by a positive gap.
        const double extent_x = h.x * std::abs(direction_b.x) + h.y * std::abs(direction_b.y) + h.z * std::abs(direction_b.z);
        const ConvexShape box_a = Box{{1.0, 5.0, 5.0}}, box_b = Box{h};
        for (double gap : {0.0, 1e-12}) {
            const Transform relative{{1.0 + extent_x + gap, 0.0, 0.0}, orientation};
            const auto input = gjk_distance(box_a, box_b, relative, broad);
            const auto result = build_epa_seed(box_a, box_b, relative, input);
            check(result.status != SeedStatus::Success && !result.seed, "independent box separating plane forbids certified penetrating seed");
        }
    }
}

} // namespace

int main() {
    test_initial_tetrahedra();
    test_horizons();
    test_hull_insertion();
    test_initial_simplex_dimensions();
    test_symmetric_and_transformed_shapes();
    test_contact_and_failures();
    test_random_penetrating_cases();
    test_random_nonpenetrating_cases();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
