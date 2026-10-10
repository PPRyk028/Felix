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
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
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
double determinant(Mat3 m) { return dot(column(m, 0), cross(column(m, 1), column(m, 2))); }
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
using Network = RigidSoftNetwork;
constexpr Vec3 gravity{0, -9.81, 0};
Network create(const SoftBody& s) {
    auto before = allocations;
    auto r = create_rigid_soft_network(s, s.plane_count());
    check(allocations > before && r.status == Create::Created, "setup allocation");
    return std::move(r.network.value());
}
CoupledRigidBody ball(Vec3 x, double radius = .1, double mass = .2, Vec3 v = {}) {
    RigidBody r{.position = x, .linear_velocity = v};
    if (mass > 0) r.mass_properties = MassProperties::sphere(mass, radius).value();
    return {r, Sphere(radius)};
}
void add(Network& n, CoupledRigidBody b) {
    auto i = n.rigid_body_count();
    check(n.add_rigid_body(b) == i, "append body");
}
template <class T> std::vector<std::byte> bytes(std::span<T> a) {
    auto v = std::as_bytes(a);
    return {v.begin(), v.end()};
}
bool identical(std::span<const std::byte> a, std::span<const std::byte> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}
RigidSoftStepResult step(Network& n, SoftBody& s, double h = .006, const RigidSoftStepOptions& o = {}) {
    // Snapshots are outside the measured interval. Compare live storage directly.
    auto bodies = bytes(n.rigid_bodies()), planes = bytes(s.planes()), walls = bytes(n.rigid_planes());
    auto x = bytes(s.positions()), v = bytes(s.velocities()), f = bytes(s.forces());
    auto g = s.gravity(), rg = n.rigid_gravity();
    auto before = allocations;
    auto r = n.step(s, h, o);
    step_allocations += allocations - before;
    ++steps;
    check(before == allocations, "allocation-free step");
    auto now = s.gravity(), nr = n.rigid_gravity();
    check(!std::memcmp(&g, &now, sizeof g) && !std::memcmp(&rg, &nr, sizeof rg) &&
              identical(planes, std::as_bytes(s.planes())) && identical(walls, std::as_bytes(n.rigid_planes())),
          "unchanged gravity and planes");
    if (r.status != Status::Stepped) {
        ++rollbacks;
        check(identical(bodies, std::as_bytes(n.rigid_bodies())) && identical(x, std::as_bytes(s.positions())) &&
                  identical(v, std::as_bytes(s.velocities())) && identical(f, std::as_bytes(s.forces())),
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
Fixture pad_fixture() {
    Fixture f;

    for (double x : {-.2, .2})
        for (double y : {0., .16})
            for (double z : {-.2, .2}) f.x.push_back({x, y, z});
    f.tets = {{0, 3, 5, 6}, {1, 0, 3, 5}, {2, 0, 3, 6}, {4, 0, 5, 6}, {7, 3, 5, 6}};
    f.orient();
    return f;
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

constexpr double quarter = .7853981633974483;
Quat turn(Vec3 d, double a) { return from_axis_angle(d, a).value(); }
double kinetic(const Network& n, const SoftBody& s) {
    double twice = 0;
    for (std::size_t i = 0; i < s.node_count(); ++i) twice += s.masses()[i] * length_squared(s.velocities()[i]);
    for (auto& c : n.rigid_bodies()) {
        auto& r = c.body;
        if (!r.mass_properties.is_static())
            twice += r.mass_properties.mass() * length_squared(r.linear_velocity) +
                     dot(r.angular_velocity, world_inertia(r) * r.angular_velocity);
    }
    return .5 * twice;
}
double clearance(const CoupledRigidBody& b, const CoupledRigidBody& sphere) {
    Vec3 p = rotate(conjugate(b.body.orientation), sphere.body.position - b.body.position);
    Vec3 h = std::get<Box>(b.shape).half_extents();
    return length(p - Vec3{std::clamp(p.x, -h.x, h.x), std::clamp(p.y, -h.y, h.y), std::clamp(p.z, -h.z, h.z)}) -
           std::get<Sphere>(sphere.shape).radius();
}
void audit(const SoftBody& s, double gap) {
    auto x = s.positions();
    for (auto t : s.tetrahedra())
        check(determinant(columns(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]])) > 0, "positive volume");
    for (auto& plane : s.planes())
        for (auto p : x) check(dot(p - plane.point, plane.normal) >= -gap, "soft plane");
}
Vec3 momentum(const Network& n, const SoftBody& s) {
    Vec3 p{};
    for (std::size_t i = 0; i < s.node_count(); ++i) p = p + s.masses()[i] * s.velocities()[i];
    for (auto& c : n.rigid_bodies())
        if (!c.body.mass_properties.is_static()) p = p + c.body.mass_properties.mass() * c.body.linear_velocity;
    return p;
}

void stack(int ratio, double stiff, double width, double dt) {
    const bool mixed = ratio == 1, heavy = ratio == 1000;
    auto f = pad_fixture();
    f.material = {stiff, .3, heavy ? 800. : 10.};
    auto s = f.create();
    s.set_gravity(gravity);
    check(s.add_plane({{}, up, mixed ? .1 : 0.}), "soft floor");
    auto n = create(s);
    n.set_rigid_gravity(gravity);
    constexpr double base = .1;
    add(n, block({0, .26, 0}, base, {width, .1, mixed ? .155 : width}));
    add(n,
        block({0, .46, 0}, base * ratio, cube, mixed ? turn(up, quarter) * turn(front, 1e-4) : turn(front, 1e-4)));
    if (mixed) {
        add(n, ball({0, .75, 0}, .19, .1));
        for (auto& c : n.rigid_bodies()) c.body.position.y += .001;
        check(n.add_rigid_plane({{.19, 0, 0}, -right}), "side wall");
    }
    Options o;
    if (!mixed) {
        if (heavy) check(step(n, s, dt).status == Status::NoConvergence, "heavy default");
        o.max_contact_passes = heavy ? 1800 : 160;
        o.max_geometry_passes = 36;
        o.gap_tolerance = heavy ? 1e-10 : 1e-8;
    }
    double weight =
        9.81 * (std::accumulate(s.masses().begin(), s.masses().end(), 0.) + base * (1 + ratio) + (mixed ? .1 : 0));
    double peak = 0, energy = 0;
    Vec3 reaction{};
    int passes = 0;
    for (int k = 0; k < (mixed ? 300 : heavy ? 24 : 80); ++k) {
        Vec3 load = mixed ? .2 * right : Vec3{};
        if (mixed) n.rigid_body(2).body.accumulated_force = load;
        Vec3 p = momentum(n, s);
        auto r = step(n, s, dt, o);
        if (!stepped(r, "stack", k)) return;
        passes = std::max(passes, r.contact_passes);
        audit(s, o.gap_tolerance);
        check(separation(n.rigid_body(0), n.rigid_body(1)) >= -o.gap_tolerance, "stack SAT");
        if (mixed) {
            auto& ball = n.rigid_body(2);
            for (int j : {0, 1}) check(clearance(n.rigid_body(j), ball) >= -o.gap_tolerance, "sphere clearance");
            check(ball.body.position.x <= o.gap_tolerance, "wall gap");
        }
        energy = kinetic(n, s);
        peak = std::max(peak, energy);
        reaction = (momentum(n, s) - p) / dt + weight * up - load;
    }
    std::cout << (mixed ? "mixed-stack" : "uniform-stack") << " ratio " << ratio << " peak/final " << peak << " " << energy
              << " support " << reaction.y << "/" << weight << " side " << reaction.x << " passes " << passes
              << '\n';
    check(energy < peak * .001 && near(reaction.y, weight, .001 * weight) &&
              (!mixed || near(reaction.x, -.2, .001)),
          "settled balance");
}
void column() {
    auto s = brick(1, 1, {.4, .15, .4}, true).create();
    s.set_gravity(gravity);
    auto n = create(s);
    n.set_rigid_gravity(gravity);
    check(n.add_rigid_plane({{}, up, .1}), "column floor");
    for (int i = 0; i < 3; ++i) {
        auto b = block({1, .1 + .2 * i, 0}, 1, cube, turn(up, i == 1 ? quarter : 0));
        b.rigid_friction = .1;
        if (i == 2) {
            b.body.angular_velocity = .15 * up;
            b.body.linear_velocity = .003 * right;
        }
        add(n, b);
    }
    Options o;
    o.max_geometry_passes = 32;
    o.max_contact_passes = 120;
    double initial = kinetic(n, s);
    int full = 0;
    for (int i = 0; i < 180; ++i) {
        auto r = step(n, s, .01, o);
        if (!stepped(r, "column", i)) return;
        audit(s, o.gap_tolerance);
        if (r.active_contacts == 20) ++full;
        auto& bottom = n.rigid_body(0).body;
        Vec3 local = rotate(conjugate(bottom.orientation), up);
        check(bottom.position.y >=
                  .1 * (std::abs(local.x) + std::abs(local.y) + std::abs(local.z)) - o.gap_tolerance,
              "floor gap");
        for (int k : {0, 1})
            check(separation(n.rigid_body(k), n.rigid_body(k + 1)) >= -o.gap_tolerance, "column SAT");
    }
    std::cout << "column full " << full << " energy " << initial << "/" << kinetic(n, s) << '\n';
    check(full > 90 && kinetic(n, s) < initial * .01, "column dissipation");
}

void refinement() {
    double previous = 1;
    for (int frames : {2, 4, 8}) {
        double h = .004 / frames;
        auto s = single().create();
        auto n = create(s);
        auto a = block({.28, .1, .26}, .23, {.07, .1, .08});
        auto b = block({.302, .27, .26}, .11, {.04, .07, .045});
        auto c = ball({.31, .39, .27}, .05, .07, {.17, -.68, .07});
        a.body.linear_velocity = {.05, -.23, .03};
        b.body.linear_velocity = {.25, -.55, -.08};
        b.body.angular_velocity = {.2, 0, .7};
        a.soft_friction = .22;
        a.rigid_friction = b.rigid_friction = c.rigid_friction = .1;
        add(n, a);
        add(n, b);
        add(n, c);
        Options o;
        o.max_contact_passes = 400;
        o.max_geometry_passes = 40;
        o.absolute_force_tolerance = 1e-8;
        o.relative_force_tolerance = 1e-11;
        o.gap_tolerance = 1e-9;
        auto start = momentum(n, s);
        Vec3 drift{};
        double linear = 0, angular = 0;
        for (int k = 0; k < frames; ++k) {
            auto x = std::vector<Vec3>(s.positions().begin(), s.positions().end());
            auto v = std::vector<Vec3>(s.velocities().begin(), s.velocities().end());
            std::array old{n.rigid_body(0).body, n.rigid_body(1).body, n.rigid_body(2).body};
            auto r = step(n, s, h, o);
            if (!stepped(r, "free collision", k)) return;
            if (k == 0)
                check(r.active_contacts >= 3 &&
                          length(n.rigid_body(2).body.linear_velocity - c.body.linear_velocity) > .001,
                      "four-body impact");
            Vec3 delta{}, transport{};
            auto orbital = [&](Vec3 p, Vec3 q, Vec3 u, Vec3 w, double mass) {
                delta = delta + mass * (cross(q, w) - cross(p, u));
                transport = transport + mass * cross(q - p, u);
            };
            for (std::size_t i = 0; i < x.size(); ++i)
                orbital(x[i], s.positions()[i], v[i], s.velocities()[i], s.masses()[i]);
            for (std::size_t i = 0; i < 3; ++i) {
                auto& p = old[i];
                auto& q = n.rigid_body(i).body;
                orbital(p.position, q.position, p.linear_velocity, q.linear_velocity, p.mass_properties.mass());
                auto l = world_inertia(p) * p.angular_velocity, m = world_inertia(q) * q.angular_velocity;
                delta = delta + m - l;
                transport =
                    transport + m - world_inertia(p) * q.angular_velocity - h * cross(p.angular_velocity, l);
            }
            drift = drift + delta;
            linear = std::max(linear, length(momentum(n, s) - start));
            angular = std::max(angular, length(delta - transport));
        }
        std::cout << "refinement " << h << " linear " << linear << " identity " << angular << " drift " << length(drift)
                  << '\n';
        check(linear < 2e-11 && angular < 1e-11 && length(drift) < previous, "free balance and refinement");
        previous = length(drift);
    }
}

void recovery() {
    auto s = single().create(), control = single().create();
    auto original = create(s);
    const auto setup = allocations;
    add(original, ball({3, .1, 0}));
    check(allocations > setup, "registration positive control");
    add(original, ball({4, .1, 0}));
    check(original.add_rigid_plane({}), "recovery floor");
    original.set_rigid_gravity(gravity);
    Network copy = original;
    Network n = std::move(copy);
    for (int k = 0; k < 14; ++k) {
        for (auto* net : {&n, &original}) {
            if (k == 8) {
                auto first = net->rigid_body(0), second = net->rigid_body(1);
                net->clear_rigid_bodies();
                add(*net, second);
                add(*net, first);
            }
            net->rigid_bodies()[0].body.accumulated_force = .1 * right;
            net->rigid_bodies()[1].body.accumulated_torque = .01 * front;
        }
        s.forces()[0] = control.forces()[0] = .1 * up;
        if (k == 5) {
            auto& b = n.rigid_body(0);
            b.soft_friction = -1;
            check(step(n, s).status == Status::InvalidInput, "invalid");
            b.soft_friction = 0;
            // Exceed the zero soft-plane capacity. Changing shape alternatives
            // would leave inactive variant bytes different from the control.
            check(s.add_plane({}), "inject excess soft plane");
            check(step(n, s).status == Status::UnsupportedConfiguration, "unsupported");
            s.clear_planes();
            auto saved = b.body.position;
            b.body.position = n.rigid_body(1).body.position;
            check(step(n, s).status == Status::IndeterminateGeometry, "ambiguous");
            b.body.position = saved;
            Options o;
            o.max_contact_passes = 0;
            o.max_geometry_passes = 0;
            check(step(n, s, .006, o).status == Status::NoConvergence, "budget");
            check(step(n, s, std::numeric_limits<double>::denorm_min()).status == Status::NumericalFailure,
                  "tiny dt");
        }
        if (!stepped(step(original, control), "control", k) || !stepped(step(n, s), "resume", k)) return;
        check(identical(std::as_bytes(s.positions()), std::as_bytes(control.positions())) &&
                  identical(std::as_bytes(s.velocities()), std::as_bytes(control.velocities())) &&
                  identical(std::as_bytes(s.forces()), std::as_bytes(control.forces())) &&
                  identical(std::as_bytes(n.rigid_bodies()), std::as_bytes(original.rigid_bodies())),
              "exact resume");
    }
}
void precision() {
    for (double offset : {1e3, 1e6, 1e11}) {
        auto fixture = single();
        for (auto& x : fixture.x) x.x += offset - 3;
        auto s = fixture.create(), ref = single().create();
        auto n = create(s), local = create(ref);
        for (auto* net : {&n, &local}) {
            double x = net == &n ? offset : 3;
            add(*net, ball({x, 0, 0}, .1, .2, {.27, .015, 0}));
            add(*net, ball({x + .2, 0, 0}, .1, 0));
        }
        if (offset > 1e10) {
            check(std::nextafter(offset, std::numeric_limits<double>::infinity()) - offset >
                          Options{}.gap_tolerance &&
                      step(n, s, .02).status == Status::NumericalFailure,
                  "ULP floor");
            std::cout << "far-origin offset " << offset << " NumericalFailure rollback\n";
            continue;
        }
        double error = 0;
        for (int k = 0; k < 12; ++k) {
            auto r = step(n, s, .02);
            if (!stepped(r, "offset", k) || !stepped(step(local, ref, .02), "local", k)) return;
            auto& a = n.rigid_body(0).body;
            auto& b = local.rigid_body(0).body;
            error = std::max(error, length((a.position - offset * right) - (b.position - 3 * right)));
        }
        std::cout << "far-origin offset " << offset << " error " << error << '\n';
        check(error < 1e-8, "local frame");
    }
}

void incline() {
    auto q = turn(front, -.20);
    auto downhill = rotate(q, right), normal = rotate(q, up);
    double g = dot(gravity, downhill), gn = -dot(gravity, normal);
    for (int mode = 0; mode < 3; ++mode) {
        auto f = brick(1, 1, {.24, .12, .32}, true);
        for (auto& x : f.x) x = rotate(q, {.37 - x.y, x.x - .04, x.z - .16});
        f.material = {8000, .3, 30};
        auto s = f.create();
        auto n = create(s);
        n.set_rigid_gravity(gravity);
        double mu = mode == 1 ? .08 : .55;
        check(n.add_rigid_plane({{}, normal, mu}), "slope");
        Vec3 x = .06 * normal + .025 * front;
        auto c = mode == 2 ? ball(x, .06, .2) : block(x, .2, {.065, .06, .055}, q);
        c.rigid_friction = mu;
        c.soft_friction = .03;
        add(n, c);
        auto& b = n.rigid_body(0).body;
        Options o;
        o.max_contact_passes = 120;
        o.max_geometry_passes = 30;
        o.friction_smoothing_velocity = 1e-4;
        constexpr double h = .006;
        double spin = 0, speed = 0;
        int hits = 0;
        for (int k = 0; k < (mode == 0 ? 25 : 100); ++k) {
            auto r = step(n, s, h, o);
            if (!stepped(r, "slope", k)) break;
            audit(s, o.gap_tolerance);
            if (k == 24) {
                speed = dot(b.linear_velocity, downhill);
                double expected = 25 * h * (mode == 0 ? 0 : mode == 1 ? g - mu * gn : g / 1.4);
                check(near(speed, expected, .0002), "incline law");
                if (mode == 2) check(std::abs(speed + .06 * b.angular_velocity.z) < .0002, "rolling slip");
            }
            if (r.active_contacts > (mode == 2 ? 1u : 4u)) {
                ++hits;
                spin = std::max(spin, length(b.angular_velocity));
            }
        }
        std::cout << "incline " << mode << " v " << speed << " hits " << hits << " spin " << spin << '\n';
        if (mode) check(hits > 0 && spin > .01, "bumper impact");
    }
}
void overhang() {
    auto f = brick(1, 1, {1.2, .15, .9}, true);
    f.material = {1e6, .3, 120};
    for (auto& p : f.x) p = p - Vec3{.1, 0, .25};
    auto s = f.create();
    auto n = create(s);
    n.set_rigid_gravity(gravity);
    auto table = block({-.5, .21, 0}, 0, {.5, .03, .25});
    table.body.linear_velocity = right;
    table.body.angular_velocity = front;
    table.body.accumulated_force = gravity;
    table.body.accumulated_torque = up;
    add(n, table);
    auto c = block({-.22, .3, 0}, .25, {.06, .06, .055});
    c.body.linear_velocity = .65 * right;
    c.soft_friction = .4;
    c.rigid_friction = .02;
    add(n, c);
    auto ball_body = ball({-.04, .28, .082}, .04, .025);
    ball_body.soft_friction = .1;
    add(n, ball_body);
    auto& b = n.rigid_body(1).body;
    auto& p = n.rigid_body(2).body;
    Options o;
    o.max_contact_passes = 250;
    o.gap_tolerance = 1e-9;
    o.max_geometry_passes = 50;
    o.friction_smoothing_velocity = .01;
    int flat = 0, rim = 0, impact = 0, cushion = 0, land = 0;
    for (int k = 0; k < 150; ++k) {
        auto r = step(n, s, .008, o);
        if (!stepped(r, "overhang", k)) break;
        audit(s, o.gap_tolerance);
        auto gap = clearance(n.rigid_body(1), n.rigid_body(2));
        check(gap >= -o.gap_tolerance && separation(n.rigid_body(0), n.rigid_body(1)) >= -o.gap_tolerance,
              "table and sphere gaps");
        if (gap <= o.gap_tolerance && p.linear_velocity.x > .1) ++impact;
        if (b.position.x < -.1 && r.active_contacts == 5) ++flat;
        if (b.position.x > 0 && b.position.y > .29 && b.angular_velocity.z < -.01 && r.active_contacts == 2 &&
            p.position.y > .2 && gap > o.gap_tolerance)
            ++rim;
        if (p.position.x > .04 && p.position.y < .192) ++cushion;
        if (b.position.x > .06 && b.position.y < .22) ++land;
    }
    std::cout << "overhang " << flat << " " << rim << " " << impact << " " << cushion << " " << land << " x/y "
              << b.position.x << " " << b.position.y << " speed " << length(b.linear_velocity) << " ball "
              << p.position.x << " " << p.position.y << '\n';
    check(flat && rim && impact && cushion && land && length(b.linear_velocity) < 1e-5 &&
              length(b.angular_velocity) < 1e-4,
          "migration");
}

// A fixed slab makes the exterior Voronoi feature independently observable.
// Drive across a triangle interior, its open boundary edge and its endpoint.
void migration() {
    auto f = brick(2, 2, {1.2, .23, 1.2});
    f.pins.fill(true);
    auto s = f.create();
    auto n = create(s);
    constexpr double radius = .11, h = .01, mass = .16;
    const Vec3 traverse{-.21, 0, -.13};
    auto c = ball({.045, .23 + radius, .045}, radius, mass, traverse);
    c.soft_friction = .02;
    add(n, c);
    Options o;
    o.max_contact_passes = 160;
    o.max_geometry_passes = 32;
    auto& b = n.rigid_body(0).body;
    int last = 0, changes = 0;
    for (int i = 0; i < 52; ++i) {
        auto next = b.position + h * traverse;
        double x = std::min(0., next.x), z = std::min(0., next.z);
        double y = .23 + std::sqrt(radius * radius - x * x - z * z);
        Vec3 target = traverse + ((y - b.position.y) / h) * up;
        b.accumulated_force = mass * ((target - b.linear_velocity) / h - 4 * up);
        auto r = step(n, s, h, o);
        if (!stepped(r, "migration", i)) return;
        Vec3 p = b.position;
        Vec3 closest{std::max(p.x, 0.), .23, std::max(p.z, 0.)};
        check(r.active_contacts == 1 && std::abs(length(p - closest) - radius) <= o.gap_tolerance, "offset slab");
        int outside = (p.x < 0) + (p.z < 0);
        if (outside != last) {
            check(outside == last + 1, "feature order");
            ++changes;
            last = outside;
        }
    }
    check(changes == 2 && length(b.angular_velocity) > .01, "face-edge-vertex and spin");
}

} // namespace
int main() {
    auto start = std::chrono::steady_clock::now();
    try {
        column();
        stack(1, 80000, .18, .004);
        stack(4, 12000, .15, .008);
        stack(20, 80000, .16, .006);
        stack(1000, 2e6, .16, .012);
        refinement();
        recovery();
        precision();
        incline();
        overhang();
        migration();

        check(!step_allocations, "no allocations");
    } catch (const std::exception& e) {
        check(false, e.what());
    }
    std::cout << checks - failures << "/" << checks << " checks; " << steps << " steps; " << rollbacks
              << " rollbacks; " << step_allocations << " step allocations; "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
    return failures != 0;
}
