#include "physics/coupling/rigid_soft_network.h"
#include "physics/coupling/rigid_soft_coupler.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/softbody/soft_body.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <new>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(std::max(size, std::size_t{1}))) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete[](p); }
void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    size = std::max(size, std::size_t{1});
#ifdef _WIN32
    if (void* p = _aligned_malloc(size, align)) return p;
#else
    const auto padding = (align - size % align) % align;
    if (size <= std::numeric_limits<std::size_t>::max() - padding)
        if (void* p = std::aligned_alloc(align, size + padding)) return p;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t alignment) noexcept { ::operator delete(p, alignment); }
void operator delete(void* p, std::size_t, std::align_val_t alignment) noexcept { ::operator delete(p, alignment); }
void operator delete[](void* p, std::size_t, std::align_val_t alignment) noexcept {
    ::operator delete[](p, alignment);
}

namespace {

using namespace physics::coupling;
using namespace physics::dynamics;
using namespace physics::geometry;
using namespace physics::math;
using namespace physics::softbody;
using Status = RigidSoftStepStatus;
using Create = RigidSoftNetworkCreateStatus;
using Tet = TetrahedronIndices;
constexpr Vec3 up{0, 1, 0};
std::size_t checks = 0, failures = 0, steps = 0, rollbacks = 0, step_allocations = 0;

bool check(bool ok, std::string_view name) {
    ++checks;
    if (!ok && ++failures <= 30) std::cerr << "FAIL " << name << '\n';
    return ok;
}

bool near(Vec3 a, Vec3 b, double tolerance) { return length(a - b) <= tolerance; }
bool near(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }

bool stepped(RigidSoftStepResult r, std::string_view label, int frame = 0) {
    if (check(r.status == Status::Stepped, label)) return true;
    if (failures <= 30)
        std::cerr << " frame " << frame << " status " << int(r.status) << " residual " << r.force_residual
                  << " penetration " << r.max_penetration << " passes " << r.geometry_passes << '/'
                  << r.contact_passes << '/' << r.outer_iterations << '/' << r.cg_iterations << '\n';
    return false;
}

Mat3 columns(Vec3 a, Vec3 b, Vec3 c) { return Mat3{{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}}; }
Vec3 column(Mat3 m, std::size_t j) { return {m(0, j), m(1, j), m(2, j)}; }
Mat3 cofactor(Mat3 m) {
    const auto a = column(m, 0), b = column(m, 1), c = column(m, 2);
    return columns(cross(b, c), cross(c, a), cross(a, b));
}
double determinant(Mat3 m) { return dot(column(m, 0), cross(column(m, 1), column(m, 2))); }
Mat3 scale(Mat3 m, double a) { return columns(a * column(m, 0), a * column(m, 1), a * column(m, 2)); }
double magnitude(Vec3 x) { return std::max({std::abs(x.x), std::abs(x.y), std::abs(x.z)}); }

struct Fixture {
    std::vector<Vec3> x;
    std::vector<Tet> tets;
    std::array<bool, 32> pins{};
    SoftBodyMaterial material{920, .3, 12};

    SoftBody create() const {
        auto r = create_soft_body(x, tets, material, std::span{pins}.first(x.size()));
        if (!r.body) throw std::runtime_error("fixture creation failed");
        return std::move(*r.body);
    }
    void orient() {
        for (auto& t : tets)
            if (determinant(columns(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]])) < 0)
                std::swap(t[1], t[2]);
    }
};

Fixture single(double side = 1) {
    // Right tet with a horizontal exposed base at y=0. The body is below it.
    Fixture f{{{}, side * Vec3{1, 0, 0}, side * Vec3{0, 0, 1}, -side * up}, {{0, 1, 2, 3}}};
    f.orient();
    return f;
}

Fixture brick(std::size_t nx, std::size_t nz, Vec3 size, bool pinned = false) {
    Fixture f;
    auto id = [=](std::size_t i, std::size_t j, std::size_t k) { return (k * 2 + j) * (nx + 1) + i; };
    for (std::size_t k = 0; k <= nz; ++k)
        for (std::size_t j = 0; j < 2; ++j)
            for (std::size_t i = 0; i <= nx; ++i) {
                f.pins[f.x.size()] = pinned && j == 0;
                f.x.push_back(
                    {size.x * double(i) / double(nx), size.y * double(j), size.z * double(k) / double(nz)});
            }
    for (std::size_t k = 0; k < nz; ++k)
        for (std::size_t i = 0; i < nx; ++i) {
            const std::array v{id(i, 0, k),     id(i + 1, 0, k),     id(i, 1, k),     id(i + 1, 1, k),
                               id(i, 0, k + 1), id(i + 1, 0, k + 1), id(i, 1, k + 1), id(i + 1, 1, k + 1)};
            for (const auto& perm : std::array<std::array<int, 3>, 6>{
                     {{1, 2, 4}, {1, 4, 2}, {2, 1, 4}, {2, 4, 1}, {4, 1, 2}, {4, 2, 1}}})
                f.tets.push_back({v[0], v[perm[0]], v[perm[0] | perm[1]], v[7]});
        }
    f.orient();
    return f;
}
RigidBody sphere(Vec3 center, double radius, double mass = 0, Vec3 v = {}) {
    RigidBody r{.position = center, .linear_velocity = v};
    if (mass > 0) r.mass_properties = MassProperties::sphere(mass, radius).value();
    return r;
}

using Network = RigidSoftNetwork;
constexpr Vec3 gravity{0, -9.81, 0};
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
Network create(const SoftBody& s, std::size_t capacity = 8) {
    auto before = allocations;
    auto r = create_rigid_soft_network(s, capacity);
    check(allocations > before && r.status == Create::Created, "setup allocation");
    return std::move(r.network.value());
}
CoupledRigidBody ball(Vec3 x, double radius = .1, double mass = .2, Vec3 v = {}) {
    return {sphere(x, radius, mass, v), Sphere(radius)};
}
void add(Network& n, CoupledRigidBody b) {
    auto i = n.rigid_body_count();
    check(n.add_rigid_body(b) == i, "append body");
}
template <class T> std::vector<std::byte> bytes(std::span<T> a) {
    auto v = std::as_bytes(a);
    return {v.begin(), v.end()};
}
RigidSoftStepResult step(Network& n, SoftBody& s, double h = .006, const RigidSoftStepOptions& o = {}) {
    auto bodies = bytes(n.rigid_bodies()), planes = bytes(s.planes()), walls = bytes(n.rigid_planes());
    auto x = bytes(s.positions()), v = bytes(s.velocities()), f = bytes(s.forces());
    auto g = s.gravity(), rg = n.rigid_gravity();
    auto before = allocations;
    auto r = n.step(s, h, o);
    step_allocations += allocations - before;
    ++steps;
    check(before == allocations, "allocation-free step");
    auto now = s.gravity(), nr = n.rigid_gravity();
    check(!std::memcmp(&g, &now, sizeof g) && !std::memcmp(&rg, &nr, sizeof rg) && planes == bytes(s.planes()) &&
              walls == bytes(n.rigid_planes()),
          "unchanged gravity and planes");
    if (r.status != Status::Stepped) {
        ++rollbacks;
        check(bodies == bytes(n.rigid_bodies()) && x == bytes(s.positions()) && v == bytes(s.velocities()) &&
                  f == bytes(s.forces()),
              "transactional rollback");
    } else {
        check(std::ranges::all_of(s.forces(), [](Vec3 a) { return length(a) == 0; }), "consume soft loads");
        for (std::size_t i = 0; i < n.rigid_body_count(); ++i) {
            const auto& c = n.rigid_body(i);
            if (c.body.mass_properties.is_static())
                check(!std::memcmp(&c, bodies.data() + i * sizeof(c), sizeof c), "preserve static body");
            else
                check(length(c.body.accumulated_force) == 0 && length(c.body.accumulated_torque) == 0,
                      "consume dynamic loads");
        }
    }
    return r;
}
void chain() {
    auto s = single().create();
    auto n = create(s);
    for (int i = 0; i < 4; ++i) add(n, ball({2 + .2 * i, 1, 0}, .1, .2, {.3 - .2 * i, 0, 0}));
    RigidSoftStepOptions o;
    o.max_contact_passes = 100;
    auto r = step(n, s, .006, o);
    check(stepped(r, "four spheres") && r.active_contacts == 3, "chain contacts");
    for (auto& b : n.rigid_bodies()) check(length(b.body.linear_velocity) < .0005, "shared velocity");
}
void setup() {
    auto source = single().create();
    auto s = std::move(source);
    check(create_rigid_soft_network(source).status == Create::InvalidMesh, "empty mesh");
    const Fixture nonmanifold{{{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, -1, 0}, {.2, .8, .2}},
                              {{0, 2, 1, 3}, {0, 1, 2, 4}, {0, 2, 1, 5}}};
    auto crowded = nonmanifold.create();
    check(create_rigid_soft_network(crowded).status == Create::NonconformingMesh,
          "three parents on a face are rejected");
    auto folded = nonmanifold;
    folded.tets.erase(folded.tets.begin() + 1);
    folded.x.erase(folded.x.begin() + 4);
    folded.tets[1][3] = 4;
    auto overlapping = folded.create();
    check(create_rigid_soft_network(overlapping).status == Create::NonconformingMesh,
          "same-side face parents are rejected");

    auto n = create(s);
    check(n.node_count() == 4 && n.element_count() == 1 && n.boundary_triangle_count() == 4 &&
              n.soft_plane_capacity() == 8 && length(n.rigid_gravity()) == 0,
          "defaults");
    auto big = std::numeric_limits<std::size_t>::max();
    check(!create_rigid_soft_network(s, big).network && !n.reserve_soft_planes(big) && n.soft_plane_capacity() == 8,
          "overflow");
    for (int i = 0; i < 9; ++i) check(s.add_plane({-2 * up, up, 0}), "soft floor");
    check(create(s, 0).soft_plane_capacity() == 9, "existing planes");
    check(step(n, s).status == Status::UnsupportedConfiguration, "excess planes");
    auto before = allocations;
    check(n.reserve_soft_planes(9) && allocations > before && n.reserve_soft_planes(1) &&
              n.soft_plane_capacity() == 9,
          "reserve");
    stepped(step(n, s), "recovered");
    before = allocations;
    add(n, ball({3, 2, 0}));
    check(allocations > before, "body scratch");
    before = allocations;
    check(n.add_rigid_plane({}) && allocations > before, "plane scratch");
    check(!n.add_rigid_plane({{}, 2 * up}) && !n.add_rigid_plane({{nan_value, 0, 0}}) &&
              !n.add_rigid_plane({{}, up, -1}) && !n.add_rigid_plane({{}, up, nan_value}) &&
              n.rigid_plane_count() == 1,
          "invalid plane");
    bool threw = false;
    try {
        (void)n.rigid_body(1);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw, "checked access");
    auto copy = n;
    auto assigned = create(s);
    assigned = n;
    stepped(step(copy, s), "copied");
    stepped(step(assigned, s), "assigned");
    auto moved = std::move(copy);
    auto dest = create(s);
    dest = std::move(assigned);
    check(step(copy, s).status == Status::InvalidInput && !copy.add_rigid_body(ball({})) &&
              !copy.add_rigid_plane({}) && !copy.reserve_soft_planes(1),
          "moved from");
    n.clear_rigid_bodies();
    n.clear_rigid_planes();
    stepped(step(n, s), "after clear");
    moved.rigid_body(0).body.position.x = 4;
    check(std::as_const(dest).rigid_body(0).body.position.x == 3 && dest.rigid_plane_count() == 1, "independent");
    stepped(step(moved, s), "move ctor");
    stepped(step(dest, s), "move assignment");
}
void mutation() {
    auto s = single().create();
    auto n = create(s);
    add(n, ball({2, .1, 0}));
    check(n.add_rigid_plane({}), "floor");
    auto& c = n.rigid_bodies()[0];
    auto& r = c.body;
    c.shape = Box{{1, 1, 1}};
    c.soft_friction = -1;
    check(step(n, s).status == Status::InvalidInput, "priority");
    c.soft_friction = 0;
    c.shape = Box{{.1, .1, .1}};
    stepped(step(n, s), "mutable Box");
    c.shape = Capsule(.1, .2);
    check(step(n, s).status == Status::UnsupportedConfiguration, "capsule");
    c.shape = Sphere(.09);
    for (double* v : {&r.position.x, &r.linear_velocity.y, &r.angular_velocity.z, &r.accumulated_force.x,
                      &r.accumulated_torque.y, &c.rigid_friction, &c.soft_friction}) {
        auto old = *v;
        *v = nan_value;
        check(step(n, s).status == Status::InvalidInput, "mutable field");
        *v = old;
    }
    c.rigid_friction = -1;
    check(step(n, s).status == Status::InvalidInput, "friction");
    c.rigid_friction = .2;
    r.orientation.w = 2;
    check(step(n, s).status == Status::InvalidInput, "rotation");
    r.orientation = {};
    check(step(n, s, std::numeric_limits<double>::denorm_min()).status == Status::NumericalFailure, "dt");
    r.mass_properties = MassProperties::sphere(2, .09).value();
    r.accumulated_force = 2 * up;
    r.accumulated_torque = {.01, 0, 0};
    stepped(step(n, s), "new mass");
    check(near(r.linear_velocity.y, .006, 1e-12) &&
              near(r.angular_velocity.x, .006 * .01 / (.4 * 2 * .09 * .09), 1e-12),
          "mutable inertia");
    r.mass_properties = {};
    r.accumulated_force = up;
    stepped(step(n, s), "now static");
    r.mass_properties = MassProperties::sphere(.2, .105).value();
    c.shape = Sphere(.105);
    auto result = step(n, s);
    check(stepped(result, "new radius") && result.active_contacts == 1 && r.position.y >= .105 - 1e-6,
          "now dynamic");
}
void policy() {
    for (bool pins : {false, true}) {
        auto f = single();
        f.pins.fill(pins);
        auto s = f.create();
        auto n = create(s);
        n.set_rigid_gravity(gravity);
        auto c = ball({.25, .1, .25}, .1, 0, {2, 3, 4});
        c.body.angular_velocity = {4, 5, 6};
        c.body.accumulated_force = up;
        c.body.accumulated_torque = {3, 4, 5};
        add(n, c);
        s.forces()[0] = up;
        if (!pins)
            for (auto& v : s.velocities()) v = .2 * up;
        auto result = step(n, s);
        check(stepped(result, "static support") && (pins || result.active_contacts > 0), "static support active");
        n.rigid_body(0).body.position = {4, 1, 0};
        stepped(step(n, s), "static separated");
        add(n, n.rigid_body(0));
        check(n.add_rigid_plane({2 * up, up}), "static exclusion");
        stepped(step(n, s), "static overlaps");
        if (pins) {
            s.forces()[1] = up;
            n.rigid_body(0).body.position = {.25, .0999995, .25};
            result = step(n, s);
            check(stepped(result, "pinned") && near(result.max_penetration, 5e-7, 1e-14), "immovable bound");
            n.rigid_body(0).body.position.y = .09;
            check(step(n, s).status == Status::InvalidInput, "pinned sphere");
            n.rigid_body(0).body.position.y = 1;
            check(s.add_plane({}) && step(n, s).status == Status::InvalidInput, "pin plane");
        }
    }
}

void parity(bool box = false) {
    auto s = single().create();
    auto empty = create(s);
    s.set_gravity(gravity);
    stepped(step(empty, s), "free");
    check(near(s.velocities()[0], .006 * gravity, 1e-12), "free predictor");
    for (double mu : {0., .3}) {
        auto f = brick(1, 1, {.54, .15, .48}, true);
        f.material = {2000, .3, 9};
        auto pad = f.create(), ref = f.create();
        auto pair = create_rigid_soft_coupler(ref).coupler.value();
        auto n = create(pad);
        auto c = ball({.32, .228, .17}, .075, .15, {.08, -.26, .04});
        if (box) {
            c.shape = Box{{.06, .075, .06}};
            c.body.mass_properties = MassProperties::box(.15, {.12, .15, .12}).value();
            c.body.orientation = *from_axis_angle({0, 0, 1}, .025);
        }
        c.soft_friction = mu;
        add(n, c);
        auto o = RigidSoftStepOptions{};
        o.max_contact_passes = 90;
        o.max_geometry_passes = 16;
        o.friction_smoothing_velocity = .012;
        int active = 0, match = 0;
        double maxdiff = 0;
        for (int i = 0; i < 40; ++i) {
            auto a = step(n, pad, .006, o);
            auto b = pair.step(ref, c.body, c.shape, mu, .006, o);
            if (!stepped(a, "trajectory", i) || !stepped(b, "pair", i)) break;
            if (a.active_contacts) ++active;
            if (a.active_contacts == b.active_contacts) ++match;
            maxdiff = std::max(maxdiff, length(n.rigid_body(0).body.position - c.body.position));
            for (std::size_t j = 0; j < pad.node_count(); ++j)
                maxdiff = std::max(maxdiff, length(pad.positions()[j] - ref.positions()[j]));
            check(near(a.max_penetration, b.max_penetration, o.gap_tolerance), "v1 gap");
        }
        std::cout << "pair " << mu << " active " << active << " match " << match << " drift " << maxdiff << '\n';
        check(active > 0 && match >= 39 && maxdiff < 2e-5 && n.rigid_body(0).body.linear_velocity.y > 0,
              "cushion rebound");
    }
}
struct Elastic {
    std::vector<Vec3> gradient;
};
Elastic elastic(const SoftBody& s) {
    Elastic out{std::vector<Vec3>(s.node_count())};
    const auto material = s.material();
    const double mu = material.youngs_modulus / (2 * (1 + material.poisson_ratio));
    const double mu_bar = (4. / 3.) * mu;
    const double lambda_bar = material.youngs_modulus / (3 * (1 - 2 * material.poisson_ratio)) + mu / 6;
    for (const auto& t : s.tetrahedra()) {
        const auto make_edges = [&](std::span<const Vec3> x) {
            return columns(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]);
        };
        const Mat3 dm = make_edges(s.rest_positions()), inv = scale(transpose(cofactor(dm)), 1 / determinant(dm));
        const Mat3 F = make_edges(s.positions()) * inv, cof = cofactor(F);
        const double j = determinant(F), ic = length_squared(column(F, 0)) + length_squared(column(F, 1)) +
                                              length_squared(column(F, 2));
        const double v = determinant(dm) / 6;
        const auto stress_col = [&](std::size_t i) {
            return (mu_bar - mu_bar / (1 + ic)) * column(F, i) + (lambda_bar * (j - 1) - mu) * column(cof, i);
        };
        const Mat3 P = columns(stress_col(0), stress_col(1), stress_col(2));
        for (std::size_t k = 1; k < 4; ++k) {
            const Vec3 force = v * (P * column(transpose(inv), k - 1));
            out.gradient[t[k]] = out.gradient[t[k]] + force;
            out.gradient[t[0]] = out.gradient[t[0]] - force;
        }
    }
    return out;
}

void isolation() {
    for (int support : {0, 1, 2}) {
        auto fixture = single();
        if (support == 2) fixture.pins[0] = fixture.pins[1] = fixture.pins[2] = true;
        auto s = fixture.create();
        auto n = create(s);
        s.positions()[3].x += .00001;
        add(n, ball({4, 2, 0}));
        add(n, ball(support == 2 ? Vec3{.25, .1, .25} : Vec3{6, .1, 0}, .1, 1e4));
        auto& r = n.rigid_body(1).body;
        r.accumulated_force = -1e7 * up;
        if (support == 1) check(n.add_rigid_plane({}), "heavy support");
        auto a = step(n, s);
        if (!stepped(a, "isolation")) continue;
        auto e = elastic(s);
        double residual = 0;
        for (std::size_t i = 0; i < s.node_count(); ++i)
            if (!s.is_pinned(i))
                residual =
                    std::max(residual, magnitude((s.masses()[i] / .006) * s.velocities()[i] + e.gradient[i]));
        std::cout << "heavy " << support << " soft residual " << residual << " global " << a.force_residual << '\n';
        check(residual < 1.1e-8 && a.active_contacts == std::size_t(support != 0), "isolated tolerance");
    }
}

// The symmetric pad has two triangles on top. Check their closed
// distances independently of the production Voronoi classification.
double top_distance(const SoftBody& s, Vec3 center) {
    double out = std::numeric_limits<double>::infinity();
    for (auto f : std::array<std::array<int, 3>, 2>{{{2, 3, 6}, {3, 6, 7}}}) {
        const std::array t{s.positions()[f[0]] - center, s.positions()[f[1]] - center,
                           s.positions()[f[2]] - center};
        auto candidate = [&](std::array<double, 3> w) {
            const Vec3 p = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
            const auto d = length(p);
            out = std::min(out, d);
        };
        const Vec3 u = t[1] - t[0], v = t[2] - t[0];
        const double uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), pu = -dot(t[0], u), pv = -dot(t[0], v);
        const double denom = uu * vv - uv * uv, a = (vv * pu - uv * pv) / denom, b = (uu * pv - uv * pu) / denom;
        if (a >= 0 && b >= 0 && a + b <= 1) candidate({1 - a - b, a, b});
        for (std::size_t i = 0; i < 3; ++i) {
            const auto j = (i + 1) % 3;
            const Vec3 edge = t[j] - t[i];
            const double u_ = std::clamp(-dot(t[i], edge) / dot(edge, edge), 0., 1.);
            std::array<double, 3> w{};
            w[i] = 1 - u_;
            w[j] = u_;
            candidate(w);
        }
    }
    return out;
}
Fixture pad_fixture() {
    Fixture f;

    for (double x : {-.2, .2})
        for (double y : {0., .16})
            for (double z : {-.2, .2}) f.x.push_back({x, y, z});
    f.tets = {{0, 3, 5, 6}, {1, 0, 3, 5}, {2, 0, 3, 6}, {4, 0, 5, 6}, {7, 3, 5, 6}};
    f.orient();
    return f;
}
void equilibrium() {
    for (bool stack : {false, true}) {
        auto f = pad_fixture();
        f.material = {6000, .3, 10};
        auto s = f.create();
        s.set_gravity(gravity);
        check(s.add_plane({}), "soft floor");
        auto n = create(s);
        n.set_rigid_gravity(gravity);
        if (stack) {
            add(n, ball({0, .24, 0}, .08, .18));
            add(n, ball({0, .42, 0}, .1, .12));
            check(n.add_rigid_plane({{-.1, 0, 0}, {1, 0, 0}}), "wall");
        }
        double total = std::accumulate(s.masses().begin(), s.masses().end(), 0.) + (stack ? .3 : 0.);
        RigidSoftStepOptions o;
        o.max_contact_passes = 100;
        o.max_geometry_passes = 16;
        constexpr double h = .008;
        double support = 0;
        int simultaneous = 0;
        for (int k = 0; k < 100; ++k) {
            Vec3 delta{};
            for (std::size_t i = 0; i < s.node_count(); ++i) delta = delta - s.masses()[i] * s.velocities()[i];
            for (auto& b : n.rigid_bodies()) delta = delta - b.body.mass_properties.mass() * b.body.linear_velocity;
            if (stack) n.rigid_body(1).body.accumulated_force = {-.15, 0, 0};
            auto result = step(n, s, h, o);
            if (!stepped(result, "balance", k)) break;
            for (std::size_t i = 0; i < s.node_count(); ++i) {
                delta = delta + s.masses()[i] * s.velocities()[i];
                check(s.positions()[i].y >= -o.gap_tolerance, "floor gap");
            }
            for (auto& b : n.rigid_bodies()) delta = delta + b.body.mass_properties.mass() * b.body.linear_velocity;
            support = delta.y / h + 9.81 * total;
            if (stack) {
                auto a = n.rigid_body(0).body.position, b = n.rigid_body(1).body.position;
                check(near(top_distance(s, a), .08, o.gap_tolerance), "soft sphere contact");
                check(length(b - a) >= .18 - o.gap_tolerance && b.x >= -o.gap_tolerance, "pair and wall gap");
                if (result.active_contacts >= 7 && std::abs(b.x) <= o.gap_tolerance &&
                    near(length(b - a), .18, o.gap_tolerance) && std::abs(delta.x / h) < .01)
                    ++simultaneous;
            }
            check(result.active_contacts > 0, "active floor");
        }
        std::cout << "stack " << stack << " support " << support << " weight " << 9.81 * total << " simultaneous "
                  << simultaneous << '\n';
        check(near(support, 9.81 * total, .01) && (!stack || simultaneous > 50), "equilibrium");
    }
}
void failures_and_precision() {
    auto s = single().create();
    auto n = create(s);
    add(n, ball({3, .1, 0}));
    add(n, ball({3, .1, 0}, .1, 0));
    s.forces()[0] = up;
    for (auto& c : n.rigid_bodies()) {
        c.body.accumulated_force = -up;
        c.body.accumulated_torque = {.01, .02, .03};
    }
    auto& r = n.rigid_body(0);
    r.soft_friction = -1;
    check(step(n, s).status == Status::InvalidInput, "bad friction");
    r.soft_friction = 0;
    r.shape = Capsule(.1, .2);
    check(step(n, s).status == Status::UnsupportedConfiguration, "bad shape");
    r.shape = Sphere(.1);
    check(step(n, s).status == Status::IndeterminateGeometry, "coincident");
    check(n.add_rigid_plane({}), "floor");
    n.rigid_body(1).body.position.y = .29;
    check(step(n, s).status == Status::NoConvergence, "infeasible pinch");
    n.clear_rigid_planes();
    r.body.position = {1e11, 0, 0};
    n.rigid_body(1).body.position = {1e11 + .2, 0, 0};
    r.body.linear_velocity = {.27, 0, 0};
    auto out = step(n, s);
    check(out.status == Status::NumericalFailure && out.geometry_passes > 0, "far contact");
    n.clear_rigid_bodies();
    add(n, ball({.25, -.25, .25}, .04));
    check(step(n, s).status == Status::IndeterminateGeometry, "enclosed");
    n.rigid_body(0).body.position = {.02, -.025, .2};
    check(step(n, s).status == Status::IndeterminateGeometry, "multiple planes");
}
void spin() {
    auto s = single().create();
    auto n = create(s);
    auto a = ball({2, .195, 0}, .1, .2, {.3, -.2, 0}), b = ball({2, 0, 0}, .1, 0);
    a.rigid_friction = .36;
    b.rigid_friction = .16;
    add(n, a);
    add(n, b);
    auto o = RigidSoftStepOptions{};
    o.max_contact_passes = 100;
    o.max_geometry_passes = 16;
    auto result = step(n, s, .006, o);
    if (!stepped(result, "spin")) return;
    const auto& r = n.rigid_body(0).body;
    Vec3 normal = normalized(r.position - b.body.position).value();
    Vec3 impulse = .2 * (r.linear_velocity - a.body.linear_velocity);
    auto slip = r.linear_velocity + cross(r.angular_velocity, -.1 * normal);
    slip = slip - dot(slip, normal) * normal;
    double j = dot(impulse, normal);
    check(
        near(impulse, j * (normal - .24 * (slip / std::hypot(length(slip), o.friction_smoothing_velocity))), 1e-8),
        "geometric friction mix");
    check(length(r.angular_velocity) > 0 &&
              near(world_inertia(r) * r.angular_velocity, cross(-.1 * normal, impulse), 1e-9),
          "dynamic radius");
}

void momentum(int shape = 0) {
    double previous = 1;
    for (double h : {.008, .004, .002}) {
        auto s = single().create();
        auto n = create(s);
        auto a = ball({.28, .1, .26}, .1, .23, {.05, -.23, .03});
        auto b = ball({.28, .27, .26}, .07, .11, {.25, -.55, -.08});
        if (shape) {
            a.shape = Box{{.07, .1, .08}};
            a.body.mass_properties = MassProperties::box(.23, {.14, .2, .16}).value();
            b.body.position.x += .022;
            if (shape == 2) {
                b.shape = Box{{.04, .07, .04}};
                b.body.mass_properties = MassProperties::box(.11, {.08, .14, .08}).value();
            }
        }
        a.soft_friction = .22;
        a.rigid_friction = .4;
        b.rigid_friction = .1;
        b.body.angular_velocity = {.2, 0, .7};
        add(n, a);
        add(n, b);
        RigidSoftStepOptions o;
        o.absolute_force_tolerance = 2e-10;
        o.relative_force_tolerance = 1e-11;
        o.gap_tolerance = 1e-9;
        o.max_contact_passes = shape ? 600 : 100;
        o.max_geometry_passes = 24;
        auto r = step(n, s, h, o);
        if (!stepped(r, "oblique")) continue;
        check(shape ? r.active_contacts >= 2 : r.active_contacts == 2, "joint impact");
        Vec3 dp{}, dl{}, transport{};
        auto accumulate = [&](Vec3 x, Vec3 dx, Vec3 p, Vec3 old) {
            dp = dp + (p - old);
            dl = dl + cross(x, p) - cross(x - dx, old);
            transport = transport + cross(dx, old);
        };
        for (std::size_t i = 0; i < s.node_count(); ++i)
            accumulate(s.positions()[i], s.positions()[i] - s.rest_positions()[i],
                       s.masses()[i] * s.velocities()[i], {});
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& old = i == 0 ? a.body : b.body;
            const auto& now = n.rigid_body(i).body;
            const double mass = old.mass_properties.mass();
            accumulate(now.position, now.position - old.position, mass * now.linear_velocity,
                       mass * old.linear_velocity);
            transport = transport + world_inertia(now) * now.angular_velocity -
                        world_inertia(old) * now.angular_velocity -
                        h * cross(old.angular_velocity, world_inertia(old) * old.angular_velocity);
            dl = dl + world_inertia(now) * now.angular_velocity - world_inertia(old) * old.angular_velocity;
        }
        std::cout << "impact " << h << " momentum " << length(dp) << " angular " << length(dl) << " discrete "
                  << length(dl - transport) << '\n';
        check(length(dp) < 1e-12 && length(dl - transport) < 1e-11 && length(dl) < previous,
              "discrete angular identity and refinement");
        previous = length(dl);
    }
}

constexpr Vec3 right{1, 0, 0}, front{0, 0, 1}, cube{.1, .1, .1};

using Options = RigidSoftStepOptions;
CoupledRigidBody block(Vec3 x, double mass = 1, Vec3 half = cube, Quat q = {}) {
    RigidBody b{.position = x, .orientation = q};
    if (mass) b.mass_properties = MassProperties::box(mass, 2 * half).value();
    return {b, Box(half)};
}
// Independent world-space projection, with no witness or reference selection.
double separation(const CoupledRigidBody& a, const CoupledRigidBody& b) {
    double best = -std::numeric_limits<double>::infinity();
    auto project = [](const CoupledRigidBody& c, Vec3 n) {
        Vec3 d = rotate(conjugate(c.body.orientation), n);
        return dot(std::get<Box>(c.shape).half_extents(), {std::abs(d.x), std::abs(d.y), std::abs(d.z)});
    };
    auto test = [&](Vec3 n) {
        if (length(n) == 0) return;
        n = n / length(n);
        best = std::max(best, std::abs(dot(b.body.position - a.body.position, n)) - project(a, n) - project(b, n));
    };
    for (auto i : {right, up, front}) {
        auto u = rotate(a.body.orientation, i);
        test(u);
        for (auto j : {right, up, front}) {
            auto v = rotate(b.body.orientation, j);
            test(v);
            test(cross(u, v));
        }
    }
    return best;
}
void heavy_stack(bool pad) {
    auto f = pad_fixture();
    f.material = {2e6, .3, 800};
    auto s = f.create();
    auto n = create(s);
    n.set_rigid_gravity(gravity);
    if (pad) {
        s.set_gravity(gravity);
        check(s.add_plane({}), "pad floor");
    } else
        check(n.add_rigid_plane({}), "stack support");
    double x = pad ? 0 : 2, y = pad ? .16 : 0;
    add(n, block({x, y + .1, 0}, .1, {.16, .1, .16}));
    add(n, block({x, y + .3, 0}, 100, cube, *from_axis_angle(front, 1e-4)));
    Options o;
    constexpr double h = .012;
    o.max_contact_passes = 2;
    check(step(n, s, h, o).status == Status::NoConvergence, "stack budget");
    o.max_contact_passes = 1800;
    o.max_geometry_passes = 36;
    o.gap_tolerance = 1e-10;
    double weight = 9.81 * (100.1 + (pad ? std::accumulate(s.masses().begin(), s.masses().end(), 0.) : 0));
    auto momentum_y = [&]() {
        double p = 0;
        for (auto& r : n.rigid_bodies()) p += r.body.mass_properties.mass() * r.body.linear_velocity.y;
        for (std::size_t i = 0; i < s.node_count(); ++i) p += s.masses()[i] * s.velocities()[i].y;
        return p;
    };
    // At ~1 kN the relative allowance dominates 1e-8 N. A tighter gap
    // limits normal refresh errors amplified by load * |delta normal|.
    const double threshold = o.absolute_force_tolerance + o.relative_force_tolerance * weight;
    double reaction = 0, peak_residual = 0, peak_penetration = 0;
    std::array<int, 4> peak{}, total{};
    for (int i = 0; i < (pad ? 24 : 3); ++i) {
        auto p = momentum_y();
        auto bottom_momentum = [&]() {
            double sum = 0;
            for (std::size_t j = 0; j < s.node_count(); ++j)
                if (s.rest_positions()[j].y == 0) sum += s.masses()[j] * s.velocities()[j].y;
            return sum;
        };
        double before = bottom_momentum();
        auto r = step(n, s, h, o);
        if (!stepped(r, "1000:1", i)) break;
        std::array work{r.geometry_passes, r.contact_passes, r.outer_iterations, r.cg_iterations};
        for (std::size_t j = 0; j < work.size(); ++j) {
            peak[j] = std::max(peak[j], work[j]);
            total[j] += work[j];
        }
        peak_residual = std::max(peak_residual, r.force_residual);
        peak_penetration =
            std::max({peak_penetration, r.max_penetration, -separation(n.rigid_body(0), n.rigid_body(1))});
        check(r.active_contacts >= 4, "heavy contacts");
        reaction = weight + (momentum_y() - p) / h;
        if (pad) {
            // Recover the floor load from the bottom nodes independently
            // of the momentum change of the entire stack.
            auto forces = elastic(s);
            double support = (bottom_momentum() - before) / h;
            for (std::size_t j = 0; j < s.node_count(); ++j)
                if (s.rest_positions()[j].y == 0) {
                    support += forces.gradient[j].y - s.masses()[j] * gravity.y;
                    check(std::abs(s.positions()[j].y) <= o.gap_tolerance, "pad floor gap");
                }
            check(near(support, reaction, .0004), "independent FEM floor reaction");
        }
    }
    std::cout << "stack pad " << pad << " N " << reaction << "/" << weight << " residual " << peak_residual << "/"
              << threshold << " penetration " << peak_penetration << "/" << o.gap_tolerance << " budgets "
              << o.max_geometry_passes << "/" << o.max_contact_passes << " peak/total gp cp oi cg";
    for (std::size_t j = 0; j < peak.size(); ++j) {
        check(peak[j] > 0 && total[j] >= peak[j], "stack work");
        std::cout << " " << peak[j] << "/" << total[j];
    }
    std::cout << '\n';
    check(peak[0] > 1 && peak[0] <= o.max_geometry_passes && peak[1] <= peak[0] * o.max_contact_passes &&
              peak[2] <= peak[1] * o.max_outer_iterations && peak[3] <= peak[2] * o.max_cg_iterations,
          "stack budgets");
    check(near(reaction, weight, .1) && peak_residual <= threshold && peak_penetration <= o.gap_tolerance,
          "settled stack");
}

void refresh() {
    // The entry patch supports the center. During one step the center
    // crosses the rim, so only the two rim contacts can stay loaded.
    auto s = single().create();
    auto n = create(s);
    add(n, block({0, 2, 0}, 0, {.1, .1, .2}));
    auto b = block({.08, 2.2, 0});
    b.body.linear_velocity = {4, -.15, 0};
    add(n, b);
    Options o;
    o.max_contact_passes = 100;
    o.max_geometry_passes = 1;
    o.gap_tolerance = 1e-9;
    auto first = step(n, s, .01, o);
    o.max_geometry_passes = 30;
    auto r = step(n, s, .01, o);
    std::cout << "rim contacts " << first.active_contacts << " -> " << r.active_contacts << " passes "
              << r.geometry_passes << '\n';
    if (!stepped(r, "rim")) return;
    auto& x = n.rigid_body(1).body;
    auto lift = x.position + rotate(x.orientation, {-.1, -.1, 0});
    check(first.status == Status::NoConvergence && first.active_contacts == 4 && r.active_contacts == 2 &&
              r.geometry_passes > 1 && lift.y > 2.1 + o.gap_tolerance &&
              std::abs(separation(n.rigid_body(0), n.rigid_body(1))) <= o.gap_tolerance,
          "retract lifted multipliers");
}

constexpr double quarter = .7853981633974483;
Quat turn(Vec3 d, double a) { return from_axis_angle(d, a).value(); }
void boundaries() {
    auto f = single();
    f.x.push_back({0, 0, -1});
    f.x.push_back({0, 1, 0});
    f.tets.push_back({0, 1, 4, 5});
    f.orient();
    auto bad = f.create();
    auto net = create(bad);
    add(net, ball({3, 0, 0}));
    stepped(step(net, bad), "sphere on split edge");
    net.rigid_body(0).shape = Box(cube);
    check(step(net, bad).status == Status::UnsupportedConfiguration, "non-manifold Box");
    auto s = single().create();
    auto n = create(s);
    auto fixed = block({3, 0, 0}, 0);
    fixed.body.linear_velocity = right;
    fixed.body.angular_velocity = front;
    fixed.body.accumulated_force = gravity;
    fixed.body.accumulated_torque = up;
    add(n, fixed);
    add(n, fixed);
    add(n, ball({3, 0, 0}, .02, 0));
    check(n.add_rigid_plane({}), "static floor");
    stepped(step(n, s), "static overlaps");
    n.clear_rigid_planes();
    n.clear_rigid_bodies();
    add(n, fixed);
    add(n, block({3, 0, 0}));
    check(step(n, s).status == Status::IndeterminateGeometry, "concentric");
    auto& c = n.rigid_body(1);
    c.body.position = {3.19, .19, 0};
    check(step(n, s).status == Status::IndeterminateGeometry, "orthogonal tie");
    c = ball({3, 0, 0}, .01);
    check(step(n, s).status == Status::IndeterminateGeometry, "medial");
    c.body.position = {3.1, .1, 0};
    check(step(n, s).status == Status::IndeterminateGeometry, "edge center");
    c.body.position = {3, .099, 0};
    stepped(step(n, s), "interior exit");
    check(c.body.position.y >= .11 - 1e-6, "escaped through nearest face");
    auto pinned = single();
    pinned.pins[0] = true;
    auto p = pinned.create();
    auto m = create(p);
    add(m, block({0, .095, 0}, 0));
    check(step(m, p).status == Status::InvalidInput, "pinned vertex inside static Box");
    Options o;
    o.gap_tolerance = 0;
    o.max_geometry_passes = 1;
    c = ball({3.13, .14, 0}, .05, 1, {-.4, -.1, 0});
    check(step(n, s, .006, o).status == Status::NoConvergence, "zero gap curved refresh");
}

void notch_certification() {
    // Two pinned tets share the face x=0. The exposed slopes y=.9|x| meet along the z axis.
    // Unequal widths leave one admissible face projection per buried corner at this scale.
    Fixture f{{{0, 0, -.5}, {0, 0, .5}, {0, -.25, 0}, {-.375, .3375, 0}, {.75, .675, 0}},
              {{0, 1, 2, 3}, {0, 1, 2, 4}}};
    f.orient();
    f.pins.fill(true);
    constexpr double dt = .1, depth = 1.4e-13;
    Options o;
    // Plane gap ~1.04e-13 fits, but the seam depth exceeds the allowance even with
    // 64 eps times the longest tet edge (<1.3 m) added to the gap tolerance.
    o.gap_tolerance = 1.1e-13;
    const auto q = turn(front, quarter);
    const auto arm = rotate(q, Vec3{-cube.x, -cube.y, cube.z});
    const auto far = ball({10, 0, 0}, .1, 0);
    for (bool moving : {false, true}) {
        auto b = block({0, -arm.y - depth, 0}, moving ? .01 : 0, cube, q);
        if (moving) {
            b.body.position.y += .01;
            b.body.linear_velocity = -.1 * up;
            check(b.body.position.y + arm.y > 0, "rotated Box starts clear of both notch slopes");
        }
        const Vec3 tip = b.body.position + dt * b.body.linear_velocity + arm;
        // Both orthogonal projections fall beyond the seam. At z=.1 the other faces
        // are far away, so the exact distance to the exterior is the distance to the seam.
        check(std::abs(tip.x) < -.9 * tip.y &&
                  std::hypot(tip.x, tip.y) > o.gap_tolerance + 64 * std::numeric_limits<double>::epsilon() * 1.3,
              "free endpoint corner buried beyond the published gap allowance");

        enum Order { BoxOnly, SphereFirst, SphereLast };
        for (auto order : {BoxOnly, SphereFirst, SphereLast}) {
            auto s = f.create();
            s.forces()[0] = up; // A successful publication would consume this load.
            auto n = create(s);
            if (order == SphereFirst) add(n, far);
            add(n, b);
            if (order == SphereLast) add(n, far);
            const auto r = step(n, s, dt, o);
            check(r.max_penetration > 0 && r.max_penetration <= o.gap_tolerance && r.outer_iterations == 0,
                  "assembled plane gaps pass without moving the free endpoint");
            check(r.status == Status::IndeterminateGeometry,
                  moving ? "reject moving Box in notch regardless of Sphere order"
                         : "reject static Box in notch regardless of Sphere order");
        }
    }
}

void rocking() {
    auto s = single().create();
    Options o;
    o.max_geometry_passes = 30;
    o.max_contact_passes = 150;
    for (double angle : {0., 1e-9, 1e-6, 1e-4})
        for (double gap : {-5e-7, 0., 5e-7}) {
            auto n = create(s);
            add(n, block({0, 2, 0}, 0, {.2, .1, .2}));
            add(n,
                block({0, 2.1 + .1 * (std::cos(angle) + std::sin(angle)) + gap, 0}, 1, cube, turn(front, angle)));
            n.set_rigid_gravity(gravity);
            for (int k = 0; k < 4; ++k) {
                auto r = step(n, s, .01, o);
                if (!stepped(r, "tilt", k)) break;
                check(r.active_contacts == 4 &&
                          std::abs(separation(n.rigid_body(0), n.rigid_body(1))) <= o.gap_tolerance,
                      "vanishing tilt");
            }
        }
    for (int i = 0; i < 3; ++i) {
        auto n = create(s);
        if (i == 0) {
            add(n, block({0, 2, 0}, 0, {.4, .1, .4}));
            add(n, block({0, 2.1 + .1 * std::sqrt(2.) - 1e-4, 0}, 1, cube, turn(up, .32) * turn(front, quarter)));
        } else if (i == 1) {
            add(n, block({0, 2, 0}, 0, {.3, .1, .1}, turn(right, quarter)));
            add(n, block({.03, 2 + .2 * std::sqrt(2.) - 1e-4, .03}, 1, {.1, .1, .3},
                         turn(up, .27) * turn(front, quarter)));
        } else {
            add(n, block({0, 2, 0}, 0));
            add(n, block({.04, 2.2, 0}));
            n.rigid_body(1).body.accumulated_torque = {0, 0, 2};
        }
        n.set_rigid_gravity(gravity);
        auto entry = n.rigid_body(1).body;
        auto r = step(n, s, .01, o);
        if (!stepped(r, "edge", i)) continue;
        auto& b = n.rigid_body(1).body;
        if (i == 1) {
            // The lower ridge lies on the world X axis translated to its top.
            auto direction = rotate(b.orientation, front);
            Vec3 ridge = rotate(b.orientation, {-.1, -.1, 0});
            auto arm = ridge - ((ridge.z + b.position.z) / direction.z) * direction;
            auto force = b.linear_velocity / .01 - gravity;
            check(near(world_inertia(entry) * b.angular_velocity / .01, cross(arm, force), 1e-6),
                  "skew edge torque");
        }
        std::cout << "edge " << i << " count " << r.active_contacts << " passes " << r.geometry_passes << " spin "
                  << length(b.angular_velocity) << '\n';
        check(r.active_contacts == (i == 1 ? 1u : 2u) &&
                  std::abs(separation(n.rigid_body(0), n.rigid_body(1))) <= o.gap_tolerance &&
                  r.force_residual < 1e-5,
              "edge balance");
        if (i) check(length(b.angular_velocity) > 1e-4 && r.geometry_passes > 1, "rotational refresh");
    }
    auto floor = create(s);
    floor.set_rigid_gravity(gravity);
    check(floor.add_rigid_plane({{}, up, .4}), "floor");
    auto c = block({2, .135, 0}, 1, cube, turn(front, .1));
    c.rigid_friction = .4;
    add(floor, c);
    int count = 0;
    for (int k = 0; k < 90; ++k) {
        auto r = step(floor, s, .008, o);
        if (!stepped(r, "settle", k)) break;
        if (r.active_contacts == 2) ++count;
        if (k == 89)
            check(r.active_contacts == 4 && length(floor.rigid_body(0).body.linear_velocity) < .001 &&
                      length(floor.rigid_body(0).body.angular_velocity) < .001,
                  "settled flat");
    }
    check(count > 0, "edge to face");
}

void swaps() {
    Options o;
    o.max_contact_passes = 250;
    o.max_geometry_passes = 40;
    o.gap_tolerance = 1e-9;
    for (int mode = 0; mode < 6; ++mode) {
        bool tie = mode == 5;
        auto s = single().create(), t = single().create();
        auto a = block({0, 2, 0}, tie ? 1 : 0, mode == 3 ? Vec3{.2, .1, .18} : cube, turn(front, tie ? -.0005 : 0));
        auto b = block({mode == 0   ? 1e-16
                        : mode == 1 ? -1e-16
                                    : 0,
                        2.2, 0},
                       1, cube,
                       mode == 2 ? turn(up, quarter)
                                 : turn(front, mode == 3 ? .001
                                               : tie     ? .0005
                                                         : 0));
        if (mode == 4) b = ball({.06, 2.2, .02}, .1, 1, {.04, 0, 0});
        b.body.linear_velocity.y = -.2;
        auto n = create(s), m = create(t);
        add(n, a);
        add(n, b);
        add(m, b);
        add(m, a);
        double err = 0;
        for (int k = 0; k < (tie ? 6 : 1); ++k) {
            auto r = step(n, s, .01, o), q = step(m, t, .01, o);
            if (!stepped(r, "swap", mode) || !stepped(q, "reverse", mode)) break;
            for (auto* network : {&n, &m}) {
                if (mode != 4)
                    check(separation(network->rigid_body(0), network->rigid_body(1)) >= -o.gap_tolerance,
                          "swap SAT");
            }
            if (k == 0 && mode <= 2)
                check(r.active_contacts == (mode == 2 ? 8u : 4u) && r.active_contacts == q.active_contacts,
                      "flush and octagon");
            check(std::max(r.force_residual, q.force_residual) < 5e-6, "swap mechanical certificate");
            for (int i = 0; i < 2; ++i) {
                auto& x = n.rigid_body(i).body;
                auto& y = m.rigid_body(1 - i).body;
                err = std::max({err, length(x.position - y.position), length(x.linear_velocity - y.linear_velocity),
                                length(x.angular_velocity - y.angular_velocity),
                                length(rotate(x.orientation, up) - rotate(y.orientation, up))});
            }
        }
        std::cout << "swap " << mode << " delta " << err << '\n';
        check(err < (tie ? .02 : 1e-10), "registration");
    }
}
void octagons() {
    auto s = single().create();
    auto n = create(s);
    auto a = block({0, 2, 0}, 0);
    auto b = block({0, 2.2, 0}, 1, cube, turn(up, quarter));
    a.rigid_friction = b.rigid_friction = .2;
    b.body.linear_velocity = {.38, -.1, .15};
    b.body.angular_velocity = 1.6 * up;
    add(n, a);
    add(n, b);
    auto r = step(n, s, .01);
    if (!stepped(r, "default sliding octagons")) return;
    check(r.active_contacts == 8, "default octagon");
    check(std::abs(separation(n.rigid_body(0), n.rigid_body(1))) <= Options{}.gap_tolerance, "octagon SAT");

    // All three pair distances are inside the predictor band. Distinct
    // yaws give eight candidates per pair, including the separated outer pair.
    n.clear_rigid_bodies();
    check(n.add_rigid_plane({1.99 * up, up, 0}), "column floor");
    n.set_rigid_gravity(gravity);
    for (int k = 0; k < 3; ++k) {
        auto b = block({0, 2 + .02 * k, 0}, 1, {.1, .01, .1}, turn(up, k * quarter / 2));
        b.body.linear_velocity = {2, -.05 * k, 0};
        add(n, b);
    }
    r = step(n, s, .01);
    if (stepped(r, "full pair candidate capacity")) check(r.active_contacts == 20, "two loaded octagons and floor");
}
void friction() {
    Options o;
    o.max_contact_passes = 180;
    o.max_geometry_passes = 48;
    o.gap_tolerance = 2e-15;
    o.absolute_force_tolerance = 2e-10;
    o.relative_force_tolerance = 1e-12;
    constexpr double h = .01;
    for (int mode = 0; mode < 3; ++mode) {
        Vec3 force{}, torque{};
        for (int k = 0; k < (mode == 0 ? 2 : 4); ++k) {
            auto s = single().create();
            auto n = create(s);
            auto q = turn(up, (k % 2) * 2 * quarter);
            auto a = block({0, 2, 0}, 0, mode == 2 ? cube : 2 * cube, q);
            auto b = block({0, mode == 1 ? 2.3 : 2.2, 0}, 1, cube, q * turn(up, mode == 2 ? quarter : 0));
            a.rigid_friction = b.rigid_friction = .2;
            b.body.linear_velocity = rotate(q, {.38, -.1, .15});
            b.body.angular_velocity = 1.6 * up;
            if (mode == 0) check(n.add_rigid_plane({2.1 * up, up, .2}), "sliding floor");
            if (mode && k < 2) add(n, a);
            add(n, b);
            if (k >= 2) add(n, a);
            auto r = step(n, s, h, o);
            if (!stepped(r, "spin slide", mode)) continue;
            auto& x = n.rigid_body(mode && k < 2 ? 1 : 0).body;
            Vec3 f = rotate(conjugate(q), (x.linear_velocity - b.body.linear_velocity) / h);
            Vec3 tau =
                rotate(conjugate(q), world_inertia(b.body) * (x.angular_velocity - b.body.angular_velocity) / h);
            Vec3 slip = rotate(conjugate(q), x.linear_velocity + cross(x.angular_velocity, -.1 * up));
            double power = dot(f - f.y * up, slip) + tau.y * x.angular_velocity.y;
            if (!k) {
                force = f;
                torque = tau;
                std::cout << "friction " << mode << " points " << r.active_contacts << " power " << power << " N "
                          << f.y << '\n';
            }
            check(power < 0 && near(f.y, .1 / h, .001) && length(f - f.y * up) <= .2 * f.y &&
                      r.active_contacts == (mode == 2 ? 8u : 4u),
                  "dissipative wrench");
            check(near(force, f, 2e-6) && near(torque, tau, 2e-7), "quarter turn and swap wrench");
        }
    }
}
} // namespace
int main() {
    try {
        setup();
        chain();
        mutation();
        policy();
        parity();
        isolation();
        equilibrium();
        failures_and_precision();
        spin();
        momentum();
        parity(true);
        momentum(1);
        momentum(2);
        heavy_stack(false);
        heavy_stack(true);
        refresh();
        boundaries();
        notch_certification();
        rocking();
        swaps();
        friction();
        octagons();
        check(!step_allocations, "step allocations");
    } catch (const std::exception& e) {
        check(false, e.what());
    }
    std::cout << checks - failures << '/' << checks << " checks; " << steps << " steps; " << rollbacks
              << " rollbacks; " << step_allocations << " step allocations\n";
    return failures != 0;
}
