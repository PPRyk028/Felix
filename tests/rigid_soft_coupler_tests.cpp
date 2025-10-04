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
#include <map>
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
void* operator new[](std::size_t size) {
    return ::operator new(size);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    ::operator delete(p);
}
void operator delete(void* p, std::size_t) noexcept {
    ::operator delete(p);
}
void operator delete[](void* p, std::size_t) noexcept {
    ::operator delete[](p);
}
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
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return ::operator new(size, alignment);
}
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t alignment) noexcept {
    ::operator delete(p, alignment);
}
void operator delete(void* p, std::size_t, std::align_val_t alignment) noexcept {
    ::operator delete(p, alignment);
}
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
using Create = RigidSoftCouplerCreateStatus;
using Tet = TetrahedronIndices;
constexpr Vec3 up{0, 1, 0};
std::size_t checks = 0, failures = 0, steps = 0, rollbacks = 0, step_allocations = 0;

bool check(bool ok, std::string_view name) {
    ++checks;
    if (!ok && ++failures <= 30) std::cerr << "FAIL " << name << '\n';
    return ok;
}

bool near(Vec3 a, Vec3 b, double tolerance) {
    return length(a - b) <= tolerance;
}
bool near(double a, double b, double tolerance) {
    return std::abs(a - b) <= tolerance;
}

struct Snapshot {
    std::vector<Vec3> x, v, f;
    Vec3 gravity;
    std::array<unsigned char, sizeof(RigidBody)> rigid{};
};
Snapshot snapshot(const SoftBody& s, const RigidBody& r) {
    Snapshot o{{s.positions().begin(), s.positions().end()},
               {s.velocities().begin(), s.velocities().end()},
               {s.forces().begin(), s.forces().end()},
               s.gravity()};
    std::memcpy(o.rigid.data(), &r, sizeof(r));
    return o;
}
bool same(std::span<const Vec3> a, std::span<const Vec3> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}
bool soft_same(const Snapshot& before, const SoftBody& s) {
    const auto gravity = s.gravity();
    return same(before.x, s.positions()) && same(before.v, s.velocities()) && same(before.f, s.forces()) &&
           std::memcmp(&before.gravity, &gravity, sizeof(gravity)) == 0;
}

RigidSoftStepResult step(RigidSoftCoupler& c, SoftBody& s, RigidBody& r, const ConvexShape& shape, double friction,
                         double dt, const RigidSoftStepOptions& options = {}) {
    const auto before = snapshot(s, r);
    const auto count = allocations;
    const auto result = c.step(s, r, shape, friction, dt, options);
    const auto used = allocations - count;
    ++steps;
    step_allocations += used;
    check(used == 0, "coupler step does not allocate");
    if (result.status != Status::Stepped) {
        ++rollbacks;
        check(soft_same(before, s) && std::memcmp(before.rigid.data(), &r, sizeof(r)) == 0,
              "both bodies roll back byte-exactly");
    } else {
        check(std::all_of(s.forces().begin(), s.forces().end(), [](Vec3 f) { return length_squared(f) == 0; }) &&
                  length_squared(r.accumulated_force) == 0 && length_squared(r.accumulated_torque) == 0,
              "success consumes loads");
        const auto gravity = s.gravity();
        check(std::memcmp(&gravity, &before.gravity, sizeof(gravity)) == 0, "success preserves gravity bytes");
        for (std::size_t i = 0; i < s.node_count(); ++i)
            if (s.is_pinned(i))
                check(std::memcmp(&s.positions()[i], &before.x[i], sizeof(Vec3)) == 0 &&
                          std::memcmp(&s.velocities()[i], &before.v[i], sizeof(Vec3)) == 0,
                      "success preserves pins");
    }
    return result;
}

bool stepped(RigidSoftStepResult r, std::string_view label, int frame = 0) {
    if (check(r.status == Status::Stepped, label)) return true;
    if (failures <= 30)
        std::cerr << " frame " << frame << " status " << int(r.status) << " residual " << r.force_residual
                  << " penetration " << r.max_penetration << " passes " << r.geometry_passes << '/'
                  << r.contact_passes << '/' << r.outer_iterations << '/' << r.cg_iterations << '\n';
    return false;
}

Mat3 columns(Vec3 a, Vec3 b, Vec3 c) {
    return Mat3{{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}};
}
Vec3 column(Mat3 m, std::size_t j) {
    return {m(0, j), m(1, j), m(2, j)};
}
Mat3 cofactor(Mat3 m) {
    const auto a = column(m, 0), b = column(m, 1), c = column(m, 2);
    return columns(cross(b, c), cross(c, a), cross(a, b));
}
double determinant(Mat3 m) {
    return dot(column(m, 0), cross(column(m, 1), column(m, 2)));
}
Mat3 scale(Mat3 m, double a) {
    return columns(a * column(m, 0), a * column(m, 1), a * column(m, 2));
}
double magnitude(Vec3 x) {
    return std::max({std::abs(x.x), std::abs(x.y), std::abs(x.z)});
}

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
                f.x.push_back({size.x * double(i) / double(nx), size.y * double(j), size.z * double(k) / double(nz)});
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

RigidSoftCoupler create(const SoftBody& s) {
    auto r = create_rigid_soft_coupler(s);
    if (!r.coupler) throw std::runtime_error("coupler fixture creation failed");
    return std::move(*r.coupler);
}
RigidBody sphere(Vec3 center, double radius, double mass = 0, Vec3 v = {}) {
    RigidBody r{.position = center, .linear_velocity = v};
    if (mass > 0) r.mass_properties = MassProperties::sphere(mass, radius).value();
    return r;
}

void creation_and_entry() {
    auto one = single();
    auto s = one.create();
    auto c = create(s);
    check(c.node_count() == 4 && c.element_count() == 1 && c.boundary_triangle_count() == 4, "one tet topology");
    auto cube = brick(1, 1, {1, 1, 1}).create();
    auto cc = create(cube);
    check(cc.node_count() == 8 && cc.element_count() == 6 && cc.boundary_triangle_count() == 12,
          "Kuhn cube topology");
    auto slab = brick(2, 2, {1, .4, 1}, true);
    for (double poisson : {-.8, .4999}) {
        slab.material.poisson_ratio = poisson;
        auto mesh = slab.create();
        const auto coupler = create(mesh);
        check(coupler.node_count() == 18 && coupler.element_count() == 24 && coupler.boundary_triangle_count() == 32,
              "24-tet pinned auxetic and nearly incompressible meshes");
    }
    auto moved = std::move(cube);
    check(create_rigid_soft_coupler(cube).status == Create::InvalidMesh, "moved-from soft body rejected");
    auto copied = cc;
    auto moved_coupler = std::move(copied);
    auto r = sphere({2, 2, 2}, .1, .3);
    stepped(step(moved_coupler, moved, r, Sphere(.1), 0, .01), "copied and moved workspace steps a moved body");
    const Fixture nonmanifold{{{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, -1, 0}, {.2, .8, .2}},
                              {{0, 2, 1, 3}, {0, 1, 2, 4}, {0, 2, 1, 5}}};
    auto crowded = nonmanifold.create();
    check(create_rigid_soft_coupler(crowded).status == Create::NonconformingMesh,
          "three parents on a face are rejected");
    auto folded = nonmanifold;
    folded.tets.erase(folded.tets.begin() + 1);
    folded.x.erase(folded.x.begin() + 4);
    folded.tets[1][3] = 4;
    auto overlapping = folded.create();
    check(create_rigid_soft_coupler(overlapping).status == Create::NonconformingMesh,
          "same-side face parents are rejected");

    const Sphere shape(.1);
    auto bad = [&](RigidSoftStepOptions o, double dt, double mu) {
        check(step(c, s, r, shape, mu, dt, o).status == Status::InvalidInput, "invalid scalar or budget");
    };
    const double inf = std::numeric_limits<double>::infinity();
    bad({}, 0, 0);
    bad({}, -1, 0);
    bad({}, inf, 0);
    bad({}, .01, -1);
    bad({}, .01, inf);
    for (double RigidSoftStepOptions::* field :
         {&RigidSoftStepOptions::gap_tolerance, &RigidSoftStepOptions::absolute_force_tolerance,
          &RigidSoftStepOptions::relative_force_tolerance, &RigidSoftStepOptions::friction_smoothing_velocity})
        for (double v : {-1., inf}) {
            RigidSoftStepOptions o;
            o.*field = v;
            bad(o, .01, 0);
        }
    for (int RigidSoftStepOptions::* field :
         {&RigidSoftStepOptions::max_outer_iterations, &RigidSoftStepOptions::max_cg_iterations,
          &RigidSoftStepOptions::max_line_search_trials, &RigidSoftStepOptions::max_contact_passes,
          &RigidSoftStepOptions::max_geometry_passes}) {
        RigidSoftStepOptions o;
        o.*field = -1;
        bad(o, .01, 0);
    }
    auto different = single(.8).create();
    check(step(c, different, r, shape, 0, .01).status == Status::InvalidInput, "rest position mismatch");
    r.orientation = {2, 0, 0, 0};
    check(step(c, s, r, Box({1, 1, 1}), 0, .01).status == Status::InvalidInput,
          "invalid quaternion precedes unsupported shape");
    r.orientation = {};
    r.accumulated_torque = {inf, 0, 0};
    check(step(c, s, r, shape, 0, .01).status == Status::InvalidInput, "invalid rigid torque");
    r.accumulated_torque = {};
    s.set_gravity({0, inf, 0});
    check(step(c, s, r, shape, 0, .01).status == Status::InvalidInput, "invalid soft gravity");
    s.set_gravity({});
    for (auto field : {s.positions(), s.velocities(), s.forces()}) {
        const auto old = field[0];
        field[0] = {0, 0, inf};
        check(step(c, s, r, shape, 0, .01).status == Status::InvalidInput, "nonfinite soft nodal field");
        field[0] = old;
    }
    check(step(c, s, r, Box({1, 1, 1}), 0, .01).status == Status::Stepped, "separated Box is supported");
    check(step(c, s, r, Capsule(.1, .2), 0, .01).status == Status::UnsupportedConfiguration,
          "Capsule is unsupported");
    check(s.add_plane({{0, -2, 0}, up, .2}), "register plane");
    const auto old_plane = s.planes()[0];
    check(step(c, s, r, shape, 0, .01).status == Status::UnsupportedConfiguration && s.plane_count() == 1 &&
              std::memcmp(&s.planes()[0], &old_plane, sizeof(old_plane)) == 0,
          "plane is unsupported and remains unchanged");

    one.pins.fill(true);
    auto p = one.create();
    auto pc = create(p);
    r = sphere({.28, .08, .25}, .1);
    check(step(pc, p, r, shape, 0, .01).status == Status::InvalidInput, "infeasible all-pinned static penetration");
    p.velocities()[0] = {.01, 0, 0};
    check(step(pc, p, r, shape, 0, .01).status == Status::InvalidInput, "pin velocity must be zero");
    p.velocities()[0] = {};
    p.positions()[0] = {.01, 0, 0};
    check(step(pc, p, r, shape, 0, .01).status == Status::InvalidInput, "pin position must equal rest");
    p.positions()[0] = {};
    r.position.y = .1 - 5e-7;
    r.linear_velocity = {4, -2, 8};
    r.accumulated_force = {7, 0, -5};
    const auto accepted = step(pc, p, r, shape, 0, .01);
    check(accepted.status == Status::Stepped && near(accepted.max_penetration, 5e-7, 1e-15) &&
              length_squared(r.linear_velocity) == 0,
          "stationary pair accepts allowed penetration and clears static velocity");
}

void delegation() {
    const auto f = single();
    for (double mass : {0., .3}) {
        auto s = f.create(), ref = f.create();
        auto c = create(s);
        auto r = sphere({2, 2, 2}, .1, mass, {.1, .2, -.4});
        r.orientation = *from_axis_angle({.3, 2, -.3}, .6);
        r.angular_velocity = {1, 2, 3};
        r.accumulated_torque = {.04, -.2, .1};
        r.accumulated_force = {1.3, 2.2, -.4};
        auto trial = r;
        s.forces()[0] = ref.forces()[0] = {.03, -.07, -.08};
        s.set_gravity(-9.81 * up);
        ref.set_gravity(s.gravity());
        check(ref.step(.01).status == SoftBodyStepStatus::Stepped && integrate(trial, .01),
              "standalone updates succeed");
        const auto expected = snapshot(ref, trial);
        stepped(step(c, s, r, Sphere(.1), .4, .01), "separated step delegates");
        check(soft_same(expected, s) && std::memcmp(expected.rigid.data(), &r, sizeof(r)) == 0,
              "separated delegation is byte exact");
    }
    auto s = f.create();
    auto c = create(s);
    auto r = sphere({2, 2, 2}, .1, .3);
    s.forces()[0] = {.001, 0, .001};
    r.accumulated_force = {1e308, 0, 0};
    check(step(c, s, r, Sphere(.1), 0, 10).status == Status::NumericalFailure,
          "rigid overflow rolls back successful soft step");
    r.accumulated_force = {};
    RigidSoftStepOptions o;
    o.max_outer_iterations = 0;
    check(step(c, s, r, Sphere(.1), 0, .1, o).status == Status::NoConvergence,
          "soft failure leaves valid rigid state untouched");
}

void geometry() {
    auto right_fixture = single();
    right_fixture.x[3] = up;
    right_fixture.orient();
    auto right = right_fixture.create();
    auto c = create(right);
    auto r = sphere({2, .25, .25}, .1, .4);
    const auto far = step(c, right, r, Sphere(.1), 0, .01);
    check(far.status == Status::Stepped && far.geometry_passes == 0, "far-side prism is separated");
    auto large_fixture = single(2);
    large_fixture.x[3] = 2 * up;
    large_fixture.orient();
    auto large = large_fixture.create();
    auto large_c = create(large);
    r = sphere({.5, .5, .5}, .1, .4);
    check(step(large_c, large, r, Sphere(.1), 0, .01).status == Status::IndeterminateGeometry,
          "sphere enclosed by tetrahedron");
    auto cube = brick(1, 1, {1, 1, 1}).create();
    auto cube_c = create(cube);
    r = sphere({.5, .5, .5}, .04, .4);
    check(step(cube_c, cube, r, Sphere(.04), 0, .01).status == Status::IndeterminateGeometry,
          "Kuhn cube interior is ambiguous");
    r = sphere({.5, 1.5, .5}, .04, .4, -10 * up);
    check(step(cube_c, cube, r, Sphere(.04), 0, .1).status == Status::IndeterminateGeometry,
          "deeply enclosed free endpoint rolls back");
    auto free_fixture = single();
    auto still_soft = free_fixture.create(), loaded_soft = free_fixture.create();
    auto static_pair = create(still_soft);
    auto still = sphere({.25, .095, .28}, .1);
    auto loaded = still;
    loaded.linear_velocity = {1e12, -1e12, 1e12};
    loaded.angular_velocity = {-1e12, 1e12, 1e12};
    loaded.accumulated_force = {1e12, 0, 0};
    loaded.accumulated_torque = {-1e12, 1e12, 0};
    const auto a = step(static_pair, still_soft, still, Sphere(.1), .25, .02);
    const auto b = step(static_pair, loaded_soft, loaded, Sphere(.1), .25, .02);
    check(a.status == Status::Stepped && a.active_contacts == 1 && b.status == Status::Stepped &&
              soft_same(snapshot(still_soft, still), loaded_soft) && std::memcmp(&still, &loaded, sizeof(still)) == 0,
          "static sphere in contact ignores stored velocities and loads");
    right.positions()[3] = right.positions()[0];
    check(step(c, right, r, Sphere(.04), 0, .01).status == Status::IndeterminateGeometry, "deformed degenerate tet");
    right.positions()[3] = -up;
    check(step(c, right, r, Sphere(.04), 0, .01).status == Status::IndeterminateGeometry, "deformed inverted tet");

    auto pinned = single();
    pinned.pins.fill(true);
    auto ps = pinned.create();
    auto pc = create(ps);
    r = sphere({1. / 3, .112, 1. / 3}, .1, .3, {.08, -.8, .05});
    bool hit = false;
    for (int i = 1; i <= 12; ++i) {
        const auto a = step(pc, ps, r, Sphere(.1), .2, .008);
        if (!stepped(a, "pinned tetrahedron centroid collision", i)) break;
        if (a.active_contacts > 0) {
            hit = true;
            check(a.active_contacts == 1 && r.position.y >= .1 - 1e-6, "interior contact enforces the gap");
            for (Vec3 x : ps.positions())
                check(length(x - r.position) > .1, "all soft vertices clear at centroid contact");
        }
    }
    check(hit, "small sphere reaches face interior and responds against all pins");
    r = sphere({1. / 3, .098, 1. / 3}, .1, .3, {0, -.1, 0});
    const auto correction = step(pc, ps, r, Sphere(.1), 0, .008);
    check(correction.status == Status::Stepped && correction.active_contacts == 1 && r.linear_velocity.y > 0,
          "embedded dynamic sphere rebounds away from the all-pinned face");
    check(step(pc, ps, r, Sphere(.1), 0, .008).status == Status::Stepped && r.position.y > .1,
          "outgoing sphere reaches separation");
}

struct Elastic {
    std::vector<Vec3> gradient;
    double energy = 0;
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
        const double j = determinant(F),
                     ic = length_squared(column(F, 0)) + length_squared(column(F, 1)) + length_squared(column(F, 2));
        const double v = determinant(dm) / 6;
        const auto d = ic - 3;
        out.energy += v * (.5 * mu * (d - 2 * (j - 1)) + .5 * lambda_bar * (j - 1) * (j - 1) +
                           .5 * mu_bar * (d / 4 - std::log1p(d / 4)));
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

using Face = std::array<std::size_t, 3>;
std::vector<Face> surface(const SoftBody& s) {
    std::map<Face, int> incidence;
    for (const auto& tet : s.tetrahedra())
        for (std::size_t i = 0; i < 4; ++i) {
            Face f{tet[(i + 1) % 4], tet[(i + 2) % 4], tet[(i + 3) % 4]};
            std::sort(f.begin(), f.end());
            ++incidence[f];
        }
    std::vector<Face> out;
    for (auto [f, count] : incidence)
        if (count == 1) out.push_back(f);
    return out;
}
struct Closest {
    Face nodes{};
    std::array<double, 3> weights{};
    Vec3 arm{};
    double distance = std::numeric_limits<double>::infinity();
};
Closest closest(const SoftBody& s, std::span<const Face> faces, Vec3 center) {
    Closest out;
    for (const auto f : faces) {
        const std::array t{s.positions()[f[0]] - center, s.positions()[f[1]] - center, s.positions()[f[2]] - center};
        auto candidate = [&](std::array<double, 3> w) {
            const Vec3 p = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
            const auto d = length(p);
            if (d < out.distance) out = {f, w, p, d};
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
std::size_t feature(const Closest& c) {
    return static_cast<std::size_t>(
        std::count_if(c.weights.begin(), c.weights.end(), [](double w) { return w > 1e-9; }));
}

// Independent oracle for one active contact. Recover its multiplier from
// rigid linear balance, then verify the nodal and angular equations separately.
double audit(const SoftBody& s, const RigidBody& r, const Snapshot& before, const RigidBody& old, const Closest& q,
             double mu, double dt, double smoothing, double tolerance, bool active) {
    auto balance = elastic(s).gradient;
    Vec3 support{};
    for (std::size_t i = 0; i < s.node_count(); ++i)
        balance[i] = balance[i] + (s.masses()[i] / dt) * (s.velocities()[i] - before.v[i]) -
                     s.masses()[i] * s.gravity() - before.f[i];
    const Vec3 lin =
        (r.mass_properties.mass() / dt) * (r.linear_velocity - old.linear_velocity) - old.accumulated_force;
    const Vec3 n = q.arm / q.distance;
    const double lambda = active ? -dot(lin, n) : 0;
    Vec3 relative = -(r.position - old.position) - cross(dt * r.angular_velocity, q.arm);
    for (std::size_t j = 0; j < 3; ++j)
        relative = relative + q.weights[j] * (s.positions()[q.nodes[j]] - before.x[q.nodes[j]]);
    const Vec3 t = relative - dot(relative, n) * n;
    const Vec3 contact = lambda * (n - mu * (t / std::hypot(length(t), dt * smoothing)));
    for (std::size_t j = 0; j < 3; ++j)
        balance[q.nodes[j]] = balance[q.nodes[j]] - q.weights[j] * contact;
    double error = magnitude(lin + contact);
    for (std::size_t i = 0; i < s.node_count(); ++i) {
        if (s.is_pinned(i))
            support = support + balance[i];
        else
            error = std::max(error, magnitude(balance[i]));
    }
    const Mat3 inertia = world_inertia(old);
    const Vec3 angular = inertia * ((r.angular_velocity - old.angular_velocity) / dt) +
                         cross(old.angular_velocity, inertia * old.angular_velocity) - old.accumulated_torque +
                         cross(q.arm, contact);
    check(error <= tolerance && magnitude(angular) <= tolerance * q.distance && lambda >= -tolerance,
          "independent published nodal and Newton-Euler balance");
    return support.y;
}

struct Motion {
    Vec3 p{}, l{};
    double t = 0, elastic = 0, nodal_kinetic = 0;
};
Motion motion(const SoftBody& s, const RigidBody& r) {
    const double m = r.mass_properties.mass();
    const Vec3 spin = world_inertia(r) * r.angular_velocity;
    Motion out{.p = m * r.linear_velocity,
               .l = cross(r.position, m * r.linear_velocity) + spin,
               .t = .5 * (m * length_squared(r.linear_velocity) + dot(r.angular_velocity, spin)),
               .elastic = elastic(s).energy};
    for (std::size_t i = 0; i < s.node_count(); ++i) {
        const Vec3 p = s.masses()[i] * s.velocities()[i];
        out.p = out.p + p;
        out.l = out.l + cross(s.positions()[i], p);
        out.nodal_kinetic += .5 * dot(p, s.velocities()[i]);
    }
    out.t += out.nodal_kinetic;
    return out;
}

RigidSoftStepOptions collision_options() {
    return {.absolute_force_tolerance = 2e-6,
            .relative_force_tolerance = 1e-7,
            .gap_tolerance = 5e-7,
            .friction_smoothing_velocity = .012,
            .max_contact_passes = 90};
}

void ring_down() {
    auto f = brick(1, 1, {.9, .44, .8}, true);
    f.material = {900, .3, 9};
    auto s = f.create();
    const auto faces = surface(s);
    auto c = create(s);
    constexpr double radius = .14, mass = .24, dt = .012, mu = .42;
    auto r = sphere({.47, .44 + radius + .095, .23}, radius, mass, {.068, 0, .023});
    s.set_gravity(-9.81 * up);
    const auto o = collision_options();
    double spin = 0, peak_wave = 0, wave = 0, support = 0;
    int first = 0, completed = 0;
    for (int i = 1; i <= 255; ++i) {
        r.accumulated_force = mass * s.gravity();
        const auto before = snapshot(s, r);
        const auto old = r;
        const auto a = step(c, s, r, Sphere(radius), mu, dt, o);
        if (!stepped(a, "oblique drop on pinned soft cushion", i)) break;
        completed = i;
        if (a.active_contacts > 0 && first == 0) first = i;
        spin = std::max(spin, length(r.angular_velocity));
        wave = motion(s, r).nodal_kinetic;
        peak_wave = std::max(peak_wave, wave);
        const auto q = closest(s, faces, r.position);
        check(q.distance >= radius - o.gap_tolerance - 1e-13, "full independent sphere gap certificate");
        if (a.active_contacts == 1) {
            check(std::abs(q.distance - radius) <= o.gap_tolerance + 1e-13, "independent active complementarity");
            support = audit(s, r, before, old, q, mu, dt, o.friction_smoothing_velocity, 6e-6, true);
        }
    }
    const double weight = (std::accumulate(s.masses().begin(), s.masses().end(), 0.) + mass) * 9.81;
    check(completed == 255 && first > 3 && spin > .05 && wave < .001 * peak_wave &&
              near(support, weight, .02 * weight),
          "ring-down spins up and settles with the correct support");
    std::cout << "drop first/last " << first << '/' << completed << " spin " << spin << " support/weight " << support
              << '/' << weight << '\n';
}

void free_collision() {
    auto f = brick(1, 1, {.65, .36, .61});
    f.material = {420, .3, 8};
    constexpr double radius = .145, mass = .22, mu = .27;
    double previous = std::numeric_limits<double>::infinity();
    for (int level : {1, 2, 4}) {
        auto s = f.create();
        auto c = create(s);
        auto r = sphere({.41, .36 + radius + .035, .19}, radius, mass, {.28, -.71, .11});
        r.orientation = *from_axis_angle({1, 2, 3}, .3);
        r.angular_velocity = {.18, -.27, .29};
        std::fill(s.velocities().begin(), s.velocities().end(), Vec3{-.06, .11, -.03});
        const auto entry = motion(s, r);
        const double initial_energy = entry.t + entry.elastic;
        const double dt = .012 / level;
        double accumulated = 0, peak = initial_energy;
        auto o = collision_options();
        int first = 0, last = 0, complete = 0;
        RigidSoftStepResult result;
        for (int i = 1; i <= 62 * level; ++i) {
            result = step(c, s, r, Sphere(radius), mu, dt, o);
            if (!stepped(result, "unconstrained oblique collision", i)) break;
            complete = i;
            if (result.active_contacts) {
                if (first == 0) first = i;
                last = i;
            }
            const auto m = motion(s, r);
            accumulated += dt * std::sqrt(3.) * double(s.node_count() + 1) * result.force_residual;
            check(length(m.p - entry.p) <= accumulated + 1e-11,
                  "linear momentum satisfies cumulative force-residual bound");
            peak = std::max(peak, m.t + m.elastic);
        }
        const auto final = motion(s, r);
        const double drift = length(final.l - entry.l);
        check(complete == 62 * level && first > 1 && last > first && result.geometry_passes == 0,
              "collision returns to separation");
        check(drift < previous, "angular drift decreases with timestep");
        previous = drift;
        check(peak <= 1.05 * initial_energy && final.t + final.elastic < initial_energy,
              "bounded energy with net dissipation");
        std::cout << "free h " << dt << " contact " << first << '/' << last << " angular drift " << drift
                  << " energy " << initial_energy << '/' << peak << '/' << final.t + final.elastic << '\n';
    }
}

void features() {
    auto f = brick(2, 2, {1, .35, 1});
    const std::size_t apex = 10; // Top center in the 3 x 2 x 3 grid.
    check(near(f.x[apex], Vec3{.5, .35, .5}, 0), "fixture identifies top center");
    f.x[apex].y += .06;
    f.pins.fill(true);
    auto s = f.create();
    auto c = create(s);
    const auto boundary = surface(s);
    check(std::count_if(boundary.begin(), boundary.end(),
                        [&](Face face) { return std::find(face.begin(), face.end(), apex) != face.end(); }) == 6,
          "raised slab vertex has six exterior parents");
    const auto o = collision_options();
    constexpr double radius = .1;
    for (const auto center : {Vec3{.5, .504, .5}, Vec3{1.062, .412, .73}}) {
        auto r = sphere(center, radius, .17, -.16 * up);
        const auto a = step(c, s, r, Sphere(radius), .12, .012, o);
        if (stepped(a, "shared boundary feature deduplicates")) {
            const auto q = closest(s, boundary, r.position);
            check(a.active_contacts == 1 && feature(q) == (center.x < 1 ? 1U : 2U),
                  "independent shared vertex/edge certificate");
        }
    }

    auto slab = brick(2, 2, {1.2, .23, 1.2});
    slab.pins.fill(true);
    auto moving = slab.create();
    auto pair = create(moving);
    const auto faces = surface(moving);
    constexpr double r0 = .11, h = .01, mass = .16;
    const Vec3 traverse{-.21, 0, -.13};
    auto ball = sphere({.045, .23 + r0, .045}, r0, mass, traverse);
    auto options = collision_options();
    options.absolute_force_tolerance = 5e-6;
    options.gap_tolerance = 2e-6;
    options.max_contact_passes = 160;
    std::vector<std::size_t> sequence;
    int complete = 0;
    for (int i = 1; i <= 52; ++i) {
        // Drive the sphere across the outside edge and corner. The vertical
        // load follows the analytic flat-slab offset surface and presses inward.
        const Vec3 next = ball.position + h * traverse;
        const double outside_x = std::min(0., next.x), outside_z = std::min(0., next.z);
        const double target_y = .23 + std::sqrt(r0 * r0 - outside_x * outside_x - outside_z * outside_z);
        Vec3 target_velocity = traverse;
        target_velocity.y = (target_y - ball.position.y) / h;
        ball.accumulated_force = mass * ((target_velocity - ball.linear_velocity) / h - 4 * up);
        const auto step_result = step(pair, moving, ball, Sphere(r0), .02, h, options);
        if (!stepped(step_result, "dynamic feature migration on the 24-tet slab", i)) break;
        complete = i;
        if (!step_result.active_contacts) continue;
        const auto q = closest(moving, faces, ball.position);
        check(q.distance >= r0 - options.gap_tolerance - 1e-13, "migration has certified independent gap");
        const auto key = feature(q);
        if (sequence.empty() || sequence.back() != key) sequence.push_back(key);
    }
    check(complete == 52 && sequence == std::vector<std::size_t>{3, 2, 1},
          "dynamic contacts migrate from face to edge to vertex");
    std::cout << "migration features";
    for (auto arity : sequence)
        std::cout << ' ' << arity;
    std::cout << " across " << complete << " frames" << '\n';
}

void precision_and_budgets() {
    auto pinned = single();
    pinned.pins.fill(true);
    auto s = pinned.create();
    auto c = create(s);
    constexpr double radius = .1, dt = .012, mass = .3;
    auto o = collision_options();
    for (int RigidSoftStepOptions::* field :
         {&RigidSoftStepOptions::max_geometry_passes, &RigidSoftStepOptions::max_contact_passes,
          &RigidSoftStepOptions::max_outer_iterations, &RigidSoftStepOptions::max_cg_iterations,
          &RigidSoftStepOptions::max_line_search_trials}) {
        auto r = sphere({.27, .096, .24}, radius, mass, {.15, -.5, .06});
        auto budget = o;
        budget.*field = 0;
        check(step(c, s, r, Sphere(radius), .3, dt, budget).status == Status::NoConvergence,
              "zero contact solver budget rolls back");
    }
    {
        auto r = sphere({.27, .096, .24}, radius, mass, {.15, -.5, .06});
        auto budget = o;
        budget.max_contact_passes = 1;
        check(step(c, s, r, Sphere(radius), .3, dt, budget).status == Status::NoConvergence,
              "one AL pass is insufficient");
    }
    {
        auto r = sphere({.27, .096, .24}, radius, mass, {.15, -.5, .06});
        auto budget = o;
        budget.max_cg_iterations = 1;
        check(step(c, s, r, Sphere(radius), .3, dt, budget).status == Status::NoConvergence,
              "one CG iteration is insufficient");
    }
    {
        auto entry = sphere({.045, .096, .25}, radius, mass, {-6, -.5, .1});
        auto restricted = o;
        restricted.max_geometry_passes = 1;
        check(step(c, s, entry, Sphere(radius), .2, dt, restricted).status == Status::NoConvergence,
              "one geometry pass fails on tangential face-to-edge crossing");
        stepped(step(c, s, entry, Sphere(radius), .2, dt, o), "full geometry budget resolves face-to-edge crossing");
    }

    auto normal = sphere({.28, .099, .25}, radius, mass, {0, -.5, 0});
    auto gap_zero = o;
    gap_zero.gap_tolerance = 0;
    const auto exact = step(c, s, normal, Sphere(radius), 0, dt, gap_zero);
    check((exact.status == Status::Stepped && near(normal.position.y, radius, 0)) ||
              exact.status == Status::NoConvergence,
          "zero gap is exact or fails honestly");

    Vec3 first{};
    for (double length_scale : {1., .001}) {
        auto f = single(length_scale);
        f.pins.fill(true);
        auto b = f.create();
        auto coupler = create(b);
        auto r = sphere(length_scale * Vec3{.28, .099, .25}, length_scale * radius,
                        mass * length_scale * length_scale * length_scale, length_scale * Vec3{0, -.5, 0});
        auto settings = o;
        settings.absolute_force_tolerance *= std::pow(length_scale, 4);
        settings.gap_tolerance *= length_scale;
        const auto result = step(coupler, b, r, Sphere(length_scale * radius), 0, dt, settings);
        if (stepped(result, "meter and millimeter contact scales")) {
            if (length_scale == 1)
                first = r.position;
            else
                check(near(r.position / length_scale, first, 2e-10), "scaled contact relative poses agree");
        }
    }
    auto local = sphere({.28, .099, .25}, radius, mass, {.06, -.5, .04});
    stepped(step(c, s, local, Sphere(radius), .14, dt, o), "near-origin precision reference");
    for (const Vec3 offset : {Vec3{1e4, -1e4, 1e4}, Vec3{1e12, 0, 0}}) {
        auto b = pinned;
        for (auto& p : b.x)
            p = p + offset;
        auto body = b.create();
        auto pair = create(body);
        auto r = sphere(offset + Vec3{.28, .099, .25}, radius, mass, {.06, -.5, .04});
        const auto a = step(pair, body, r, Sphere(radius), .14, dt, o);
        if (offset.x < 1e10) {
            if (stepped(a, "moderate translated contact succeeds"))
                check(near(r.position - offset, local.position, 3e-9), "translated relative pose agrees");
        } else {
            check(a.status == Status::NumericalFailure, "extreme origin reports inadequate precision");
        }
    }
}

Fixture tetra(std::array<Vec3, 4> points, bool pinned = true) {
    Fixture f{{points.begin(), points.end()}, {{0, 1, 2, 3}}};
    f.pins.fill(pinned);
    f.orient();
    return f;
}

RigidBody box_body(Vec3 center, Vec3 half, double mass, Vec3 velocity = {}, Quat q = {}) {
    RigidBody r{.position = center, .orientation = q, .linear_velocity = velocity};
    if (mass > 0) r.mass_properties = MassProperties::box(mass, 2 * half).value();
    return r;
}

Vec3 lowest_corner(Vec3 half, Quat q) {
    const Vec3 n = rotate(conjugate(q), -up);
    return rotate(q, {std::copysign(half.x, n.x), std::copysign(half.y, n.y), std::copysign(half.z, n.z)});
}

RigidSoftStepOptions box_options(double force = .002, double gap = 1e-5) {
    return {.absolute_force_tolerance = force,
            .relative_force_tolerance = 0,
            .gap_tolerance = gap,
            .friction_smoothing_velocity = .012,
            .max_contact_passes = 160,
            .max_geometry_passes = 12};
}

void sphere_domain() {
    auto s = tetra({Vec3{}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}}).create();
    auto c = create(s);
    for (double gap : {1e-6, .41}) {
        auto r = sphere({.10, .12, .50}, .30, .2);
        RigidSoftStepOptions o;
        o.gap_tolerance = gap;
        check(step(c, s, r, Sphere(.30), 0, .02, o).status == Status::IndeterminateGeometry,
              "center-in-solid sphere intersecting two planes is rejected");
    }
    auto r = sphere({.60, .05, .60}, .20, .2);
    if (stepped(step(c, s, r, Sphere(.20), 0, .02), "unique exterior sphere plane permits recovery"))
        check(r.position.y <= -.20 + 1e-6, "single-face sphere escapes through the unique plane");

    Fixture edge{{{}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, -1, 0}, {0, 0, -1}}, {{0, 1, 2, 3}, {0, 1, 4, 5}}};
    edge.orient();
    auto pinched = edge.create();
    auto pinched_pair = create(pinched);
    r = sphere({2, 2, 2}, .1, .2);
    stepped(step(pinched_pair, pinched, r, Sphere(.1), 0, .01), "Sphere retains edge-pinched mesh support");
    check(step(pinched_pair, pinched, r, Box({.1, .1, .1}), 0, .01).status == Status::UnsupportedConfiguration,
          "Box rejects a four-incident exterior edge");
}

Vec3 linear_balance(const RigidBody& before, const RigidBody& after, double dt) {
    return (before.mass_properties.mass() / dt) * (after.linear_velocity - before.linear_velocity) -
           before.accumulated_force;
}

Vec3 angular_balance(const RigidBody& before, const RigidBody& after, double dt) {
    const auto inertia = world_inertia(before);
    return inertia * ((after.angular_velocity - before.angular_velocity) / dt) +
           cross(before.angular_velocity, inertia * before.angular_velocity) - before.accumulated_torque;
}

void box_geometry() {
    auto s = tetra({Vec3{2.98, 0, 0}, {0, 2.98, 0}, {0, 0, 2.98}, {4, 4, 4}}).create();
    auto c = create(s);
    constexpr Vec3 half{1, 1, 1}, end{1, 1, 1};
    constexpr double allowed = .01, dt = .02;
    const Vec3 n = end / std::sqrt(3.);
    const double depth = (3 - 2.98) / std::sqrt(3.);
    check(3 * (1 - allowed) < 2.98 && depth > allowed, "axis erosion misses diagonal corner penetration");
    auto o = box_options(1e-5, allowed);
    auto r = box_body({}, half, 0);
    check(step(c, s, r, Box(half), 0, dt, o).status == Status::InvalidInput,
          "static corner burial exceeds gap tolerance");
    r = box_body({}, half, .7);
    const auto old = r;
    const auto a = step(c, s, r, Box(half), 0, dt, o);
    if (stepped(a, "dynamic diagonal corner burial recovers")) {
        const auto arm = rotate(r.orientation, end);
        const double penetration = dot(n, r.position + arm) - 2.98 / std::sqrt(3.);
        check(penetration <= allowed && a.active_contacts == 1, "true Euclidean corner gap is certified");
        const Vec3 reaction = linear_balance(old, r, dt);
        check(near(reaction, dot(reaction, n) * n, 2e-5) &&
                  near(angular_balance(old, r, dt), cross(arm - penetration * n, reaction), 2e-5),
              "independent diagonal normal linear and angular balance");
        const auto force = elastic(s).gradient;
        check(std::all_of(force.begin(), force.end(), [](Vec3 v) { return magnitude(v) < 1e-12; }),
              "stationary pinned nodes transmit reaction without internal strain");
    }

    auto outer = tetra({Vec3{}, {6, 0, 0}, {0, 6, 0}, {0, 0, 6}}).create();
    auto outer_c = create(outer);
    r = box_body({1, 1, 1}, {.1, .1, .1}, .3);
    check(step(outer_c, outer, r, Box({.1, .1, .1}), .1, .01).status == Status::IndeterminateGeometry,
          "enclosed Box rejected");
    r = box_body({-.095, -.095, .45}, {.1, .1, .1}, .3);
    check(step(outer_c, outer, r, Box({.1, .1, .1}), .1, .01).status == Status::IndeterminateGeometry,
          "buried non-coplanar exit tie");
    auto inner = tetra({Vec3{}, {.2, 0, 0}, {0, .2, 0}, {0, 0, .2}}).create();
    auto inner_c = create(inner);
    r = box_body({}, half, .3);
    check(step(inner_c, inner, r, Box(half), 0, .01).status == Status::IndeterminateGeometry,
          "enclosed soft solid rejected");
    auto graze = tetra({Vec3{1, 1, 0}, {1.4, 1.1, .1}, {1.1, 1.5, .1}, {1.25, 1.2, .5}}).create();
    auto graze_c = create(graze);
    check(step(graze_c, graze, r, Box(half), 0, .01).status == Status::IndeterminateGeometry,
          "unresolved edge grazing rejected");

    auto vertex = tetra({Vec3{.14, .99, .08}, {-.14, 1.3, .1}, {.4, 1.2, .05}, {.13, 1.24, .42}}).create();
    auto vertex_c = create(vertex);
    r = box_body({}, half, 0);
    check(step(vertex_c, vertex, r, Box(half), 0, .01).status == Status::InvalidInput,
          "penetrating soft vertex certifies the immovable Box face contact");

    const Vec3 diagonal = Vec3{1, 1, 0} / std::sqrt(2.);
    const Vec3 across = Vec3{1, -1, 0} / std::sqrt(2.), center{.99, .99, 0};
    auto skew = tetra({center - .3 * across, center + .3 * across, center + .3 * diagonal + Vec3{0, 0, .35},
                       center + .28 * diagonal - Vec3{0, 0, .3}})
                    .create();
    auto skew_c = create(skew);
    check(step(skew_c, skew, r, Box(half), 0, .01).status == Status::InvalidInput,
          "skew-edge penetration is detected with both sets of vertices clear");
    r = box_body({}, half, .3);
    const auto skew_step = step(skew_c, skew, r, Box(half), 0, .01, box_options());
    check(skew_step.status == Status::Stepped && skew_step.active_contacts == 1 && dot(r.position, diagonal) < 0,
          "dynamic Box separates along the independently known skew-edge normal");

    const Vec3 normal = *normalized(Vec3{1, .02, 0}), edge = *normalized(Vec3{.02, -1, 0});
    const Vec3 q = Vec3{.015, 1, 0} - .05 * normal;
    auto far = tetra({q - .18 * edge, q + .18 * edge, q + .002 * normal + Vec3{0, 0, .2},
                      q + .003 * normal - Vec3{0, 0, .17}})
                   .create();
    auto far_c = create(far);
    r = box_body({}, {.015, 1, 1}, .3);
    const auto clear = step(far_c, far, r, Box({.015, 1, 1}), 0, .01);
    check(clear.status == Status::Stepped && clear.geometry_passes == 0 && clear.active_contacts == 0,
          "thin-Box far-side skew edge delegates separated");

    const Vec3 plate{10, .05, 10}, slope = *normalized(Vec3{.006, 1, 0});
    const Vec3 back{10, -.05, 10}, p = Vec3{10, .051, 10};
    check(dot(back, slope) > 0 && .1 * slope.y > .09, "length-based cone rejects a false positive hemisphere");
    auto backing = tetra({p, p + Vec3{.2, -.0012, 0}, p + Vec3{0, 0, .2}, p + Vec3{0, .2, 0}}).create();
    auto backing_c = create(backing);
    r = box_body({}, plate, .4);
    const auto back_contact = step(backing_c, backing, r, Box(plate), 0, .01, box_options(.002, .01));
    check(back_contact.status == Status::Stepped && back_contact.active_contacts == 0 &&
              length_squared(r.angular_velocity) == 0,
          "wide thin plate creates no false backside reaction");
}

void box_refresh() {
    auto f = brick(1, 1, {.94, .38, .76}, true);
    f.material = {550, .3, 7};
    auto s = f.create();
    auto c = create(s);
    const Vec3 half{.16, .092, .108};
    const auto q = *from_axis_angle({.56, .16, 1}, .23);
    constexpr double h = .019, m = .24;
    const auto initial = Vec3{.685, .379, .21} - lowest_corner(half, q);
    auto r = box_body(initial, half, m, {.15, -.46, .03}, q);
    r.angular_velocity = {.23, -.21, .35};
    s.set_gravity(-9.81 * up);
    r.accumulated_force = m * s.gravity();
    auto o = box_options();
    o.max_geometry_passes = 1;
    const auto rejected = step(c, s, r, Box(half), .24, h, o);
    check(rejected.status == Status::NoConvergence && rejected.geometry_passes == 1,
          "one rotating Box geometry pass fails");
    o.max_geometry_passes = 4;
    const auto accepted = step(c, s, r, Box(half), .24, h, o);
    stepped(accepted, "four-pass budget resolves rotating Box corner");
    check(accepted.geometry_passes > 1 && accepted.geometry_passes <= 4, "rotated geometry was refreshed");
    std::cout << "Box refresh penetration " << rejected.max_penetration << " residual " << rejected.force_residual
              << " passes " << accepted.geometry_passes << '\n';
    // With one pinned planar witness and zero friction, the converged
    // frozen normal solve is a single scalar effective-mass equation.
    f.pins.fill(true);
    auto pinned = f.create();
    auto pair = create(pinned);
    auto body = box_body(initial, half, m, {.04, -.46, .02}, q);
    body.angular_velocity = {.23, -.21, .35};
    body.accumulated_force = -9.81 * m * up;
    const Vec3 arm = lowest_corner(half, q), j = cross(arm, up);
    const Vec3 dx = h * body.linear_velocity + h * h * linear_acceleration(body);
    const Vec3 dtheta = h * body.angular_velocity + h * h * angular_acceleration(body);
    const Vec3 spin_response = world_inverse_inertia(body) * j;
    const double frozen_gap = (body.position + arm).y - .38 + dot(up, dx) + dot(j, dtheta);
    const double reaction = -frozen_gap / (h * h * (1 / m + dot(j, spin_response)));
    const Vec3 rotation = dtheta + h * h * reaction * spin_response;
    const auto dq = *from_axis_angle(rotation, length(rotation));
    const double fresh_gap = (body.position + dx + (h * h * reaction / m) * up + rotate(dq, arm)).y - .38;
    check(reaction > 0 && fresh_gap > o.gap_tolerance,
          "analytic frozen candidate violates fresh active gap after rotation");
    o.max_geometry_passes = 1;
    const auto pinned_rejected = step(pair, pinned, body, Box(half), 0, h, o);
    check(pinned_rejected.status == Status::NoConvergence, "analytic rotational gap case rolls back after one pass");
    o.max_geometry_passes = 4;
    stepped(step(pair, pinned, body, Box(half), 0, h, o), "analytic rotational gap resolves after refreshing");
    std::cout << "Box one-pass analytic active-gap error " << fresh_gap << '\n';
}

void box_drop() {
    auto f = brick(2, 2, {.94, .38, .76}, true);
    f.material = {4500, .3, 8};
    const auto surface_height = [](double x, double z) {
        return .38 + .24 * std::abs(x - .47) + .21 * std::abs(z - .38);
    };
    for (auto& p : f.x)
        if (p.y > 0) p.y = surface_height(p.x, p.z);
    auto s = f.create();
    auto owner = create(s);
    auto copy = owner;
    auto c = std::move(copy);
    const Vec3 half{.115, .082, .081};
    const auto q = *from_axis_angle({.56, .16, 1}, .06);
    constexpr double h = .0045, m = .12;
    Vec3 center{.492, 0, .363};
    for (std::size_t i = 0; i < 8; ++i) {
        const Vec3 corner{(i & 1) ? half.x : -half.x, (i & 2) ? half.y : -half.y, (i & 4) ? half.z : -half.z};
        const auto arm = rotate(q, corner);
        center.y = std::max(center.y, surface_height(center.x + arm.x, center.z + arm.z) - arm.y);
    }
    center.y += .005;
    auto r = box_body(center, half, m, {.018, 0, .008}, q);
    s.set_gravity(-9.81 * up);
    const auto o = box_options(.004);
    int free = 0, complete = 0;
    double peak_spin = 0, support = 0;
    RigidSoftStepResult result;
    for (int i = 1; i <= 290; ++i) {
        r.accumulated_force = m * s.gravity();
        auto reference = r;
        check(integrate(reference, h), "free falling Box reference integrates");
        const auto before = snapshot(s, r);
        result = step(c, s, r, Box(half), .32, h, o);
        if (!stepped(result, "Box drops and rocks on a pinned soft cushion", i)) break;
        complete = i;
        if (result.geometry_passes == 0 && i < 10) {
            ++free;
            check(std::memcmp(&reference, &r, sizeof(r)) == 0, "byte-exact pre-impact Box delegation");
        }
        peak_spin = std::max(peak_spin, length(r.angular_velocity));
        const auto gradient = elastic(s).gradient;
        support = 0;
        for (std::size_t j = 0; j < s.node_count(); ++j)
            if (s.is_pinned(j)) support += (gradient[j] - s.masses()[j] * s.gravity() - before.f[j]).y;
    }
    const double weight = (std::accumulate(s.masses().begin(), s.masses().end(), 0.) + m) * 9.81;
    check(complete == 290 && free >= 3 && peak_spin > .05 && length(r.angular_velocity) < .05 &&
              result.active_contacts >= 3 && near(support, weight, .025 * weight),
          "Box settles into multi-point equilibrium with correct vertical reaction");
    std::cout << "Box drop frames " << complete << " early free " << free << " peak spin " << peak_spin
              << " final contacts " << result.active_contacts << " support/weight " << support << '/' << weight
              << '\n';
}

void flat_cushion_landings() {
    struct Case {
        std::size_t divisions;
        double x, z, tilt;
    };
    constexpr std::array cases{Case{1, .71, .19, .06}, Case{2, .47, .38, .06}, Case{2, .47, .38, 0},
                               Case{1, .47, .38, .06}, Case{1, .47, .38, 0}};
    constexpr Vec3 half{.115, .082, .081};
    constexpr double dt = .0045, mass = .12;
    const auto options = box_options(.004);
    for (const auto test : cases) {
        auto f = brick(test.divisions, test.divisions, {.94, .38, .76}, true);
        f.material = {4500, .3, 8};
        auto s = f.create();
        auto c = create(s);
        const auto q = *from_axis_angle({.56, .16, 1}, test.tilt);
        auto r = box_body({test.x, .385 - lowest_corner(half, q).y, test.z}, half, mass, {}, q);
        s.set_gravity(-9.81 * up);
        RigidSoftStepResult last;
        int frames = 0;
        for (int frame = 1; frame <= 290; ++frame) {
            r.accumulated_force = mass * s.gravity();
            last = step(c, s, r, Box(half), .32, dt, options);
            if (!stepped(last, "flat cushion landing", frame)) break;
            ++frames;
        }
        const auto gradient = elastic(s).gradient;
        double reaction = 0;
        for (std::size_t j = 0; j < s.node_count(); ++j)
            if (s.is_pinned(j)) reaction += (gradient[j] - s.masses()[j] * s.gravity()).y;
        const double weight = (std::accumulate(s.masses().begin(), s.masses().end(), 0.) + mass) * 9.81;
        check(frames == 290 && last.active_contacts >= 4 && length(r.angular_velocity) < .05 &&
                  std::abs(r.linear_velocity.y) < .005 && last.max_penetration <= options.gap_tolerance &&
                  near(reaction, weight, .025 * weight),
              "flat cushion retains four contacts and balances weight");
        std::cout << "flat " << test.divisions << ' ' << test.x << ' ' << test.tilt << " frames " << frames
                  << " contacts " << last.active_contacts << " spin " << length(r.angular_velocity) << " vy "
                  << r.linear_velocity.y << " support/weight " << reaction << '/' << weight << '\n';
    }
}

void anisotropic_face_prism() {
    constexpr Vec3 half{10, .05, 10}, corner{-10, -.05, 10};
    const Vec3 n = *normalized(Vec3{.02, -1, 0});
    const double defect = 2 * half.x * n.x;
    check(near(defect, .4, .001) && std::abs(n.y) > std::abs(n.x),
          "shallower bottom corner faces plane with nonzero global defect");
    const auto top = [](double x, double z) { return Vec3{x, .38 + .02 * (x + 10), z}; };
    auto f = tetra({top(-10.4, 9.5), top(-10.4, 10.5), top(-9.999, 10), {-10.4, .05, 10.1}}, false);
    f.pins[3] = true;
    auto s = f.create();
    auto c = create(s);
    const auto options = box_options(1e-4);
    constexpr double dt = .01;
    auto r = box_body({0, .43 + .00004, 0}, half, .25);
    const auto hover = step(c, s, r, Box(half), 0, dt, options);
    check(hover.status == Status::Stepped && hover.active_contacts == 0 && length_squared(r.angular_velocity) == 0,
          "anisotropic plate hovers within the guard band without reaction");
    r = box_body({0, .43 - .0002, 0}, half, .25, {0, -.03, 0});
    const auto old = r;
    const auto faces = surface(s);
    const auto pressed = step(c, s, r, Box(half), 0, dt, options);
    if (stepped(pressed, "anisotropic front face presses into a deformable tilted pad")) {
        const Vec3 front = r.position + rotate(r.orientation, corner);
        const Vec3 force = linear_balance(old, r, dt);
        const auto front_witness = closest(s, faces, front);
        const Vec3 arm = front + front_witness.arm - r.position;
        check(pressed.active_contacts > 0 && length(force) > .01 &&
                  near(angular_balance(old, r, dt), cross(arm, force), .002),
              "the anisotropic plate reaction acts near its front corner");
        for (double x : {-half.x, half.x})
            for (double z : {-half.z, half.z}) {
                const auto witness = closest(s, faces, r.position + rotate(r.orientation, {x, half.y, z}));
                check(witness.distance > .075, "every back-face corner remains clear of the tilted pad");
            }
    }
}

void box_refinement() {
    auto f = brick(1, 1, {.85, .36, .66});
    f.material = {520, .3, 7};
    const Vec3 half{.16, .092, .108};
    const auto q = *from_axis_angle({.56, .16, 1}, .27);
    const auto o = box_options(.002, 7e-6);
    double previous = std::numeric_limits<double>::infinity();
    for (int level : {1, 2, 4}) {
        const double h = .008 / level;
        auto s = f.create();
        auto c = create(s);
        auto r = box_body(Vec3{.59, .387, .17} - lowest_corner(half, q), half, .235, {.14, -.59, .087}, q);
        r.angular_velocity = {.24, -.38, .48};
        std::fill(s.velocities().begin(), s.velocities().end(), Vec3{-.04, .075, -.025});
        const auto entry = motion(s, r);
        double bound = 0, peak = entry.t + entry.elastic;
        int first = 0, last = 0, complete = 0;
        RigidSoftStepResult result;
        for (int i = 1; i <= 70 * level; ++i) {
            result = step(c, s, r, Box(half), .22, h, o);
            if (!stepped(result, "free oblique Box collision", i)) break;
            complete = i;
            if (result.active_contacts) {
                if (first == 0) first = i;
                last = i;
            }
            const auto current = motion(s, r);
            bound += h * std::sqrt(3.) * double(s.node_count() + 1) * result.force_residual;
            check(length(entry.p - current.p) <= bound + 1e-10,
                  "Box linear momentum obeys cumulative residual bound");
            peak = std::max(peak, current.t + current.elastic);
        }
        const auto final = motion(s, r);
        const double drift = length(final.l - entry.l);
        check(complete == 70 * level && first > 1 && last > first && result.geometry_passes == 0,
              "Box collides and separates");
        check(peak <= 1.05 * (entry.t + entry.elastic) && final.t + final.elastic < entry.t + entry.elastic,
              "Box collision dissipates energy");
        check(drift < previous, "Box angular drift decreases under refinement");
        previous = drift;
        std::cout << "Box refinement " << h << " frames " << complete << " contacts " << first << '/' << last
                  << " drift " << drift << '\n';
    }
}

void box_seam() {
    auto f = brick(1, 1, {.94, .38, .76});
    f.pins.fill(true);
    auto s = f.create();
    auto c = create(s);
    const Vec3 half{.10, .09, .075};
    const Vec3 diagonal = half / length(half);
    const auto q = *from_axis_angle(cross(diagonal, -up), std::acos(dot(diagonal, -up)));
    constexpr double h = .004, m = .19, crossing_x = .51, seam_z = crossing_x * .76 / .94;
    const auto o = box_options(1e-5, 1e-7);
    const Vec3 arm = lowest_corner(half, q);
    auto exact = box_body(Vec3{crossing_x, .38 - .000001, seam_z} - arm, half, m, {}, q);
    exact.accumulated_force = -5 * m * up;
    const auto at_seam = step(c, s, exact, Box(half), 0, h, o);
    check(at_seam.status == Status::Stepped && at_seam.active_contacts == 1,
          "coplanar seam produces only one corner constraint");
    auto r = box_body(Vec3{crossing_x, .38 + .00001, seam_z - .009} - arm, half, m, {0, -.003, .16}, q);
    int complete = 0;
    bool before = false, after = false, started = false;
    for (int i = 1; i <= 35; ++i) {
        r.accumulated_force = -5 * m * up;
        const auto old = r;
        const auto row = step(c, s, r, Box(half), 0, h, o);
        if (!stepped(row, "continuous corner contact across coplanar seam", i)) break;
        complete = i;
        if (row.active_contacts > 0) started = true;
        if (!started) continue;
        const auto current_arm = lowest_corner(half, r.orientation);
        const Vec3 p = r.position + current_arm;
        const Vec3 f_r = linear_balance(old, r, h);
        check(row.active_contacts == 1 && f_r.y > 0 && near(f_r, dot(f_r, up) * up, 2e-5),
              "a single uninterrupted corner load crosses the diagonal");
        check(p.y >= .38 - o.gap_tolerance && near(angular_balance(old, r, h), cross(current_arm, f_r), 2e-6),
              "seam gap and rigid torque independently certify");
        before |= p.z < p.x * .76 / .94;
        after |= p.z > p.x * .76 / .94;
    }
    check(complete == 35 && before && after, "corner slides across both coplanar triangles with gravity throughout");
    std::cout << "Box seam frames " << complete << " sides " << before << '/' << after << '\n';
}

Fixture trough() {
    Fixture f;
    std::map<std::array<int, 3>, std::size_t> ids;
    const auto node = [&](int x, int y, int z) {
        const auto [where, added] = ids.try_emplace({x, y, z}, f.x.size());
        if (added) {
            f.pins[f.x.size()] = x != 0 || y != 0;
            f.x.push_back({double(x), double(y), double(z)});
        }
        return where->second;
    };
    for (const auto cell : std::array<std::array<int, 2>, 3>{{{0, 0}, {1, 0}, {0, 1}}}) {
        std::array<std::size_t, 8> v{};
        for (int i = 0; i < 8; ++i)
            v[i] = node(cell[0] + (i & 1), cell[1] + ((i >> 1) & 1), i >> 2);
        for (const auto& perm :
             std::array<std::array<int, 3>, 6>{{{1, 2, 4}, {1, 4, 2}, {2, 1, 4}, {2, 4, 1}, {4, 1, 2}, {4, 2, 1}}})
            f.tets.push_back({v[0], v[perm[0]], v[perm[0] | perm[1]], v[7]});
    }
    f.orient();
    return f;
}

void box_crease() {
    auto s = trough().create();
    auto c = create(s);
    constexpr double h = .01, m = .2;
    const Vec3 half{.13, .13, .08};
    const auto q = *from_axis_angle({0, 0, 1}, std::acos(-1.) / 4);
    const double start = 1 + std::sqrt(2.) * half.x - .00005;
    auto r = box_body({start, start, .55}, half, m, {-.02, -.02, 0}, q);
    const auto o = box_options(5e-5, 2e-7);
    int complete = 0;
    RigidSoftStepResult row;
    Vec3 f_r{};
    for (int i = 1; i <= 48; ++i) {
        r.accumulated_force = {-.7, -.7, 0};
        const auto old = r;
        const auto before = snapshot(s, r);
        row = step(c, s, r, Box(half), 0, h, o);
        if (!stepped(row, "Box settles simultaneously against two crease walls", i)) break;
        complete = i;
        f_r = linear_balance(old, r, h);
        const auto grad = elastic(s).gradient;
        for (std::size_t j = 0; j < s.node_count(); ++j)
            if (!s.is_pinned(j))
                check(near(grad[j] + (s.masses()[j] / h) * (s.velocities()[j] - before.v[j]), {}, 1e-8),
                      "independent free-nodal balance away from pinned crease walls");
        // The four symmetric corner positions have x- and y-normal torque
        // pairs about the center. Their resultant torque is zero.
        check(near(angular_balance(old, r, h), {}, 8e-6), "independent crease Newton-Euler torque balance");
    }
    check(complete == 48 && row.active_contacts >= 2 && near(f_r, {.7, .7, 0}, 4e-5) &&
              length(r.linear_velocity) < .002,
          "both noncoplanar wall reactions support settled Box");
    std::cout << "Box crease frames " << complete << " final contacts " << row.active_contacts << " reactions "
              << f_r.x << '/' << f_r.y << '\n';
}

} // namespace
int main() {
    try {
        creation_and_entry();
        sphere_domain();
        box_geometry();
        box_refresh();
        box_drop();
        flat_cushion_landings();
        anisotropic_face_prism();
        box_refinement();
        box_seam();
        box_crease();
        delegation();
        geometry();
        features();
        precision_and_budgets();
        ring_down();
        free_collision();
        check(allocations > 0, "setup allocation positive control");
    } catch (const std::exception& e) {
        check(false, e.what());
    }
    std::cout << checks - failures << '/' << checks << " checks; " << steps << " steps; " << rollbacks
              << " rollbacks; " << step_allocations << " step allocations\n";
    return failures != 0;
}
