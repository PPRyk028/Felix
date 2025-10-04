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
#include <numbers>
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
struct Motion {
    Vec3 p{};
    double t = 0, elastic = 0, nodal_kinetic = 0;
};
Motion motion(const SoftBody& s, const RigidBody& r) {
    const double m = r.mass_properties.mass();
    const Vec3 spin = world_inertia(r) * r.angular_velocity;
    Motion out{.p = m * r.linear_velocity,
               .t = .5 * (m * length_squared(r.linear_velocity) + dot(r.angular_velocity, spin)),
               .elastic = elastic(s).energy};
    for (std::size_t i = 0; i < s.node_count(); ++i) {
        const Vec3 p = s.masses()[i] * s.velocities()[i];
        out.p = out.p + p;
        out.nodal_kinetic += .5 * dot(p, s.velocities()[i]);
    }
    out.t += out.nodal_kinetic;
    return out;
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

Vec3 linear_balance(const RigidBody& before, const RigidBody& after, double dt) {
    return (before.mass_properties.mass() / dt) * (after.linear_velocity - before.linear_velocity) -
           before.accumulated_force;
}

Vec3 angular_balance(const RigidBody& before, const RigidBody& after, double dt) {
    const auto inertia = world_inertia(before);
    return inertia * ((after.angular_velocity - before.angular_velocity) / dt) +
           cross(before.angular_velocity, inertia * before.angular_velocity) - before.accumulated_torque;
}

constexpr double g = 9.81;
constexpr Vec3 small_box{.115, .082, .081};
constexpr double frame_time = .0045;

Fixture cushion(std::size_t divisions = 2) {
    auto mesh = brick(divisions, divisions, {.94, .38, .76}, true);
    mesh.material = {4500, .3, 8};
    return mesh;
}
void gravity_load(SoftBody& soft, RigidBody& rigid) {
    soft.set_gravity(-g * up);
    rigid.accumulated_force = rigid.mass_properties.mass() * soft.gravity();
}
double weight(const SoftBody& soft, const RigidBody& rigid) {
    return (std::accumulate(soft.masses().begin(), soft.masses().end(), 0.) + rigid.mass_properties.mass()) * g;
}
double support(const SoftBody& soft) {
    const auto grad = elastic(soft).gradient;
    double value = 0;
    for (std::size_t i = 0; i < soft.node_count(); ++i)
        if (soft.is_pinned(i)) value += (grad[i] - soft.masses()[i] * soft.gravity()).y;
    return value;
}
double energy(const SoftBody& soft, const RigidBody& rigid) {
    const auto m = motion(soft, rigid);
    double potential = g * rigid.mass_properties.mass() * rigid.position.y;
    for (std::size_t i = 0; i < soft.node_count(); ++i)
        potential += g * soft.masses()[i] * soft.positions()[i].y;
    return m.t + m.elastic + potential;
}
void audit_exchange(const SoftBody& soft, const RigidBody& rigid, const Snapshot& s0, const RigidBody& r0, double dt,
                    double length_scale, double force_tolerance) {
    // Fixtures place every contact on the free top nodes. Infer the nodal
    // contact loads from the published state and independently balance their
    // resultant and moment against the rigid Newton-Euler equations.
    const auto grad = elastic(soft).gradient;
    Vec3 force{}, moment{};
    for (std::size_t i = 0; i < soft.node_count(); ++i) {
        if (soft.is_pinned(i)) continue;
        const Vec3 fc = grad[i] + (soft.masses()[i] / dt) * (soft.velocities()[i] - s0.v[i]) -
                        soft.masses()[i] * soft.gravity() - s0.f[i];
        force = force + fc;
        moment = moment + cross(soft.positions()[i] - rigid.position, fc);
    }
    check(length(force + linear_balance(r0, rigid, dt)) <= force_tolerance,
          "published nodal and rigid linear balances agree");
    check(length(moment + angular_balance(r0, rigid, dt)) <= length_scale * force_tolerance,
          "published common-point loads balance discrete rigid torque");
}

double box_depth(const SoftBody&, std::span<const Face>, const RigidBody&, Vec3);

void sliding() {
    for (bool ball : {true, false}) {
        auto s = cushion().create();
        const auto before_setup = allocations;
        auto c = create(s);
        check(allocations > before_setup, "coupler setup allocates its workspace");
        constexpr double radius = .105, mass = .12, speed = .22;
        const ConvexShape shape = ball ? ConvexShape{Sphere(radius)} : ConvexShape{Box(small_box)};
        const Vec3 initial{.38, .38 + (ball ? radius : small_box.y) + .0002, .25};
        auto r =
            ball ? sphere(initial, radius, mass, {speed, 0, 0}) : box_body(initial, small_box, mass, {speed, 0, 0});
        // Counterspin cancels the initial angular momentum about a rigid
        // contact point. A separate zero-spin case measures ordinary rolling.
        if (ball) r.angular_velocity.z = 2.5 * speed / radius;
        gravity_load(s, r);
        const auto faces = surface(s);
        const auto options = box_options(.001);
        const double initial_energy = energy(s, r);
        double peak = initial_energy;
        int completed = 0, sampled = 0;
        for (int frame = 1; frame <= 200; ++frame) {
            gravity_load(s, r);
            const auto old = r;
            const auto before = snapshot(s, r);
            const auto result = step(c, s, r, shape, .42, frame_time, options);
            if (!stepped(result, ball ? "Sphere sliding to rest" : "Box sliding to rest", frame)) break;
            ++completed;
            peak = std::max(peak, energy(s, r));
            check(result.max_penetration <= options.gap_tolerance, "sliding state satisfies published gap budget");
            if (result.active_contacts > 0 && frame % 25 == 0) {
                ++sampled;
                if (ball) {
                    const auto q = closest(s, faces, r.position);
                    check(q.distance >= radius - options.gap_tolerance - 1e-12, "independent Sphere gap");
                } else {
                    check(box_depth(s, faces, r, small_box) <= options.gap_tolerance + 2e-12,
                          "independent sliding Box gap");
                }
                audit_exchange(s, r, before, old, frame_time, .25, .025);
            }
        }
        const double final = energy(s, r);
        check(completed == 200 && sampled >= 6 && std::abs(r.linear_velocity.x) < .15 * speed,
              "frictional slip decays to near rest");
        check(peak <= initial_energy + .002 && final < initial_energy - .0001,
              "mechanical energy stays bounded with net loss");
        std::cout << "Sliding " << (ball ? "sphere" : "box") << " frames " << completed << " final vx "
                  << r.linear_velocity.x << " energy " << initial_energy << '/' << peak << '/' << final << '\n';
    }
}

void creep() {
    constexpr double inclination = .08, mu = .32;
    const auto orientation = *from_axis_angle({0, 0, 1}, inclination);
    check(std::tan(inclination) < mu, "incline lies below the static slip angle");
    const Vec3 uphill = rotate(orientation, {1, 0, 0});
    std::array<double, 2> speeds{};
    for (std::size_t experiment = 0; experiment < 2; ++experiment) {
        auto f = cushion();
        for (auto& p : f.x)
            p = rotate(orientation, p);
        auto s = f.create();
        auto c = create(s);
        auto r =
            box_body(rotate(orientation, {.55, .38 + small_box.y + .00025, .245}), small_box, .12, {}, orientation);
        auto o = box_options(.001);
        o.friction_smoothing_velocity = experiment == 0 ? .024 : .006;
        double begin = 0;
        int completed = 0;
        for (int frame = 1; frame <= 230; ++frame) {
            gravity_load(s, r);
            const auto result = step(c, s, r, Box(small_box), mu, frame_time, o);
            if (!stepped(result, "inclined Box creep", frame)) break;
            if (frame == 150) begin = dot(r.position, uphill);
            completed = frame;
        }
        speeds[experiment] = (begin - dot(r.position, uphill)) / (80 * frame_time);
        check(completed == 230 && speeds[experiment] > 0 && speeds[experiment] < .02 &&
                  std::abs(speeds[experiment] + dot(r.linear_velocity, uphill)) < .001,
              "settled sub-threshold creep stays slow");
    }
    const double ratio = speeds[0] / speeds[1];
    check(ratio >= 3.4 && ratio <= 4.6, "quartering smoothing velocity quarters steady creep");
    std::cout << "Creep coarse/fine ratio " << speeds[0] << '/' << speeds[1] << ' ' << ratio << '\n';
}

void rolling() {
    constexpr double radius = .13, mass = .18, v0 = .6, target = 5. / 7.;
    double previous = 1, rolling_error = 1;
    for (int k = 0; k < 3; ++k) {
        const bool free = k == 0;
        const double young = free ? 1500. : (k == 1 ? 2200. : 12000.);
        const double thick = free ? .12 : .065, dt = k == 2 ? .003 : .006;
        auto f = brick(1, 1, {.94, thick, .76}, !free);
        f.material = {young, .3, 8};
        // The downhill normal transfers backward horizontal momentum to
        // the free slab while friction spins the sphere in the rolling sense.
        const auto ramp = *from_axis_angle({0, 0, 1}, -.30);
        if (free)
            for (auto& p : f.x)
                p = rotate(ramp, p);
        auto s = f.create();
        auto c = create(s);
        const Vec3 center = free ? rotate(ramp, {.32, thick + radius, .175}) : Vec3{.32, thick + radius, .175};
        auto r = sphere(center, radius, mass, {v0, 0, 0});
        auto o = box_options(.0008, 3e-6);
        o.friction_smoothing_velocity = k == 2 ? .003 : .009;
        double bound = 0;
        const int frames = int(std::round(.27 / dt));
        int complete = 0;
        for (int frame = 1; frame <= frames; ++frame) {
            if (free)
                r.accumulated_force = -mass * g * up;
            else
                gravity_load(s, r);
            const auto result = step(c, s, r, Sphere(radius), .5, dt, o);
            if (!stepped(result, "Sphere rolling", frame)) break;
            ++complete;
            if (free) {
                bound += dt * double(s.node_count() + 1) * result.force_residual;
                check(std::abs(motion(s, r).p.x - mass * v0) < bound + 1e-10,
                      "rolling recoil preserves horizontal momentum");
            }
        }
        const double slab_mass = std::accumulate(s.masses().begin(), s.masses().end(), 0.);
        const double slab_v = (motion(s, r).p.x - mass * r.linear_velocity.x) / slab_mass;
        const double lab = r.linear_velocity.x / v0, relative = (r.linear_velocity.x - slab_v) / v0;
        const double spin = -radius * r.angular_velocity.z / v0;
        check(complete == frames && spin > 0, "zero-spin rolling launch spins in the rolling direction");
        if (free) {
            check(slab_v < 0 && relative > lab && std::abs(relative - spin) < .12,
                  "free slab recoils and alters relative rolling kinematics");
        } else {
            const double error = std::abs(lab - target), kinematic = std::abs(spin / lab - 1);
            check(error < previous && kinematic < rolling_error,
                  "stiff pinned refinement approaches classical rolling");
            previous = error;
            rolling_error = kinematic;
        }
        std::cout << "Rolling " << k << " frames " << complete << " lab/relative/spin " << lab << '/' << relative
                  << '/' << spin << '\n';
    }
    check(previous < .035 && rolling_error < .03, "finest pinned rolling is close to 5/7 and no slip");
}

void translation_and_symmetry() {
    auto f = cushion();
    const auto yaw = *from_axis_angle(up, std::numbers::pi / 2);
    const Vec3 offset{1e4, -1e4, 1e4};
    auto translated = f, turned = f;
    for (auto& p : translated.x)
        p = p + offset;
    const Vec3 pivot{.47, 0, .38};
    for (auto& p : turned.x)
        p = pivot + rotate(yaw, p - pivot);
    auto s = f.create(), t = translated.create(), u = turned.create();
    auto a = create(s), b = create(t), c = create(u);
    const auto tilt = *from_axis_angle({.56, .16, 1}, .042);
    auto r = box_body({.54, .384 - lowest_corner(small_box, tilt).y, .25}, small_box, .12, {.085, -.07, .025}, tilt);
    auto rt = r, ru = r;
    rt.position = rt.position + offset;
    ru.position = pivot + rotate(yaw, ru.position - pivot);
    ru.orientation = yaw * ru.orientation;
    ru.linear_velocity = rotate(yaw, ru.linear_velocity);
    const auto opt = box_options(.003);
    double translation = 0, rotation = 0;
    int complete = 0;
    for (int i = 1; i <= 40; ++i) {
        gravity_load(s, r);
        gravity_load(t, rt);
        const auto base = step(a, s, r, Box(small_box), .32, frame_time, opt);
        const auto tr = step(b, t, rt, Box(small_box), .32, frame_time, opt);
        if (!stepped(base, "local oblique Box trajectory", i) || !stepped(tr, "translated oblique Box trajectory", i))
            break;
        translation = std::max(translation, length(r.position - (rt.position - offset)));
        translation =
            std::max(translation, small_box.x * length(rotate(r.orientation, up) - rotate(rt.orientation, up)));
        for (std::size_t j = 0; j < s.node_count(); ++j)
            translation = std::max(translation, length(s.positions()[j] - (t.positions()[j] - offset)));
        if (i <= 35) {
            gravity_load(u, ru);
            if (!stepped(step(c, u, ru, Box(small_box), .32, frame_time, opt), "quarter-turn Box trajectory", i))
                break;
            rotation = std::max(
                {rotation, length(pivot + rotate(yaw, r.position - pivot) - ru.position),
                 frame_time * length(rotate(yaw, r.linear_velocity) - ru.linear_velocity),
                 (frame_time * small_box.x) * length(rotate(yaw, r.angular_velocity) - ru.angular_velocity),
                 small_box.x * length(rotate(yaw * r.orientation, {1, 0, 0}) - rotate(ru.orientation, {1, 0, 0}))});
            for (std::size_t j = 0; j < s.node_count(); ++j) {
                rotation =
                    std::max(rotation, length(pivot + rotate(yaw, s.positions()[j] - pivot) - u.positions()[j]));
                rotation =
                    std::max(rotation, frame_time * length(rotate(yaw, s.velocities()[j]) - u.velocities()[j]));
            }
        }
        complete = i;
    }
    check(complete == 40 && translation < 5e-7, "40-step translation invariance at moderate world offset");
    check(complete >= 35 && rotation < 3e-8, "35-step quarter-turn physical covariance");
    std::cout << "Invariance frames " << complete << " translation/rotation " << translation << '/' << rotation
              << '\n';

    const Vec3 far_offset{1e12, 0, 0};
    for (auto& p : f.x)
        p = p + far_offset;
    f.pins.fill(true);
    auto far = f.create();
    auto pair = create(far);
    auto unsettled = box_body(far_offset + Vec3{.55, .379 - lowest_corner(small_box, tilt).y, .23}, small_box, .12,
                              {.062, -.25, .028}, tilt);
    gravity_load(far, unsettled);
    auto settings = box_options(2e-5);
    check(std::nextafter(1e12, std::numeric_limits<double>::infinity()) - 1e12 > settings.gap_tolerance,
          "extreme world coordinate ULP exceeds the gap allowance");
    const auto failed = step(pair, far, unsettled, Box(small_box), .28, .012, settings);
    check(failed.status == Status::NumericalFailure, "unrepresentable contacting far-origin state rolls back");
    std::cout << "Far-origin status " << int(failed.status) << " residual " << failed.force_residual << '\n';
}

void directional_mtd() {
    constexpr Vec3 half{1, 1, 1};
    constexpr double allowance = .01, depth = .015, dt = .02;
    const double z = .36 / std::sqrt(3.);
    auto s = tetra({Vec3{-.36, 1 - depth, -z}, {.36, 1 - depth, -z}, {0, 1 - depth, 2 * z}, {0, 1.27, 0}}).create();
    auto c = create(s);
    auto r = box_body({}, half, 0);
    auto opts = box_options(1e-5, allowance);
    check(depth > allowance && depth < 2 * allowance &&
              step(c, s, r, Box(half), 0, dt, opts).status == Status::InvalidInput,
          "interior parallel face exceeds the directional gap budget");
    r = box_body({}, half, .45);
    if (stepped(step(c, s, r, Box(half), 0, dt, opts), "dynamic Box clears interior parallel triangle")) {
        const auto inverse = conjugate(r.orientation);
        for (std::size_t i = 0; i < 3; ++i) {
            const double y = rotate(inverse, s.positions()[i] - r.position).y;
            check(y >= half.y - allowance, "independent directional depth after dynamic response");
        }
    }
}

void budget_recovery() {
    constexpr Vec3 half{.16, .092, .108};
    for (bool ball : {true, false}) {
        auto f = brick(1, 1, {.94, .38, .76}, true);
        f.material = {550, .3, 7};
        auto s = f.create();
        auto c = create(s);
        const auto tilt = *from_axis_angle({.56, .16, 1}, .23);
        const ConvexShape shape = ball ? ConvexShape{Sphere(.14)} : ConvexShape{Box(half)};
        auto r = ball
                     ? sphere({.685, .379 + .14, .21}, .14, .24, {.15, -.46, .03})
                     : box_body(Vec3{.685, .379, .21} - lowest_corner(half, tilt), half, .24, {.15, -.46, .03}, tilt);
        r.angular_velocity = {.23, -.21, .35};
        gravity_load(s, r);
        s.forces()[1] = {.005, -.008, .003};
        r.accumulated_torque = {.0001, -.0003, .0004};
        constexpr double dt = .019;
        auto o = box_options(.002);
        for (auto [field, value] : std::array{std::pair{&RigidSoftStepOptions::max_geometry_passes, 0},
                                              std::pair{&RigidSoftStepOptions::max_contact_passes, 1},
                                              std::pair{&RigidSoftStepOptions::max_outer_iterations, 0},
                                              std::pair{&RigidSoftStepOptions::max_cg_iterations, 1}}) {
            auto limited = o;
            limited.*field = value;
            const auto fail = step(c, s, r, shape, .24, dt, limited);
            check(fail.status == Status::NoConvergence, "tight peak-impact budget rolls back");
        }
        if (!ball) {
            auto limited = o;
            limited.max_geometry_passes = 1;
            check(step(c, s, r, shape, .24, dt, limited).status == Status::NoConvergence,
                  "rotational one-pass refresh rolls back");
        }
        const auto before_impact = r;
        const auto resumed = step(c, s, r, shape, .24, dt, o);
        if (stepped(resumed, "peak-impact trajectory resumes immediately")) {
            check(resumed.active_contacts > 0 &&
                      length(linear_balance(before_impact, r, dt)) > o.absolute_force_tolerance,
                  "resumption resolves a loaded impact frame");
            for (int i = 1; i <= 12; ++i) {
                gravity_load(s, r);
                if (!stepped(step(c, s, r, shape, .24, .0045, o), "post-recovery coupled trajectory", i)) break;
            }
        }
    }
}

std::array<Vec3, 8> box_points(const RigidBody& r, Vec3 half) {
    std::array<Vec3, 8> points{};
    for (std::size_t i = 0; i < 8; ++i)
        points[i] = r.position + rotate(r.orientation, {i & 1 ? half.x : -half.x, i & 2 ? half.y : -half.y,
                                                        i & 4 ? half.z : -half.z});
    return points;
}
bool inside(const SoftBody& s, Vec3 p) {
    for (const auto& t : s.tetrahedra()) {
        const auto x = s.positions()[t[0]];
        const auto d = columns(s.positions()[t[1]] - x, s.positions()[t[2]] - x, s.positions()[t[3]] - x);
        const double det = determinant(d);
        const auto b = (transpose(cofactor(d)) * (p - x)) / det;
        constexpr double numerical = 3e-13;
        if (std::min({b.x, b.y, b.z, 1 - b.x - b.y - b.z}) >= -numerical) return true;
    }
    return false;
}
double triangle_margin(const std::array<Vec3, 3>& t, const std::array<Vec3, 8>& corners, Quat q, Vec3 center) {
    // Project the actual eight Box vertices on each world-space SAT axis.
    // This is independent of the production radius and local-coordinate test.
    constexpr std::array<Vec3, 3> basis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    const std::array edges{t[1] - t[0], t[2] - t[1], t[0] - t[2]};
    double best = -std::numeric_limits<double>::infinity();
    const auto axis = [&](Vec3 n) {
        const Vec3 u = n / length(n);
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (auto v : t) {
            const auto p = dot(v - center, u);
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
        double blo = std::numeric_limits<double>::infinity(), bhi = -blo;
        for (auto v : corners) {
            const auto p = dot(v - center, u);
            blo = std::min(blo, p);
            bhi = std::max(bhi, p);
        }
        best = std::max({best, lo - bhi, blo - hi});
    };
    axis(cross(edges[0], edges[1]));
    for (auto b : basis) {
        const Vec3 n = rotate(q, b);
        axis(n);
        for (auto e : edges) {
            const Vec3 u = cross(e, n);
            if (length(u) > 1e-13 * length(e)) axis(u);
        }
    }
    return best;
}
double box_depth(const SoftBody& s, std::span<const Face> faces, const RigidBody& r, Vec3 half) {
    const auto corners = box_points(r, half);
    double depth = 0;
    for (const auto& f : faces) {
        const std::array t{s.positions()[f[0]], s.positions()[f[1]], s.positions()[f[2]]};
        depth = std::max(depth, -triangle_margin(t, corners, r.orientation, r.position));
        for (auto vertex : t) {
            const auto p = rotate(conjugate(r.orientation), vertex - r.position);
            depth =
                std::max(depth, std::min({half.x - std::abs(p.x), half.y - std::abs(p.y), half.z - std::abs(p.z)}));
        }
    }
    for (auto p : corners)
        if (inside(s, p)) depth = std::max(depth, closest(s, faces, p).distance);
    return depth;
}
void ring_down_box() {
    auto s = cushion().create();
    const auto faces = surface(s);
    auto c = create(s);
    const auto q = *from_axis_angle({.56, .16, 1}, .06);
    auto r = box_body({.57, .385 - lowest_corner(small_box, q).y, .25}, small_box, .12, {.01, 0, .003}, q);
    const auto o = box_options(.004);
    double peak = 0, tail = 0, depth = 0;
    int complete = 0;
    RigidSoftStepResult row;
    for (int i = 1; i <= 320; ++i) {
        gravity_load(s, r);
        row = step(c, s, r, Box(small_box), .32, frame_time, o);
        if (!stepped(row, "flat deformable Box ring-down", i)) break;
        ++complete;
        tail = motion(s, r).nodal_kinetic;
        peak = std::max(tail, peak);
        const double current = box_depth(s, faces, r, small_box);
        depth = std::max(depth, current);
        check(current <= o.gap_tolerance + 2e-12, "independent triangle/corner/vertex limits hold at each frame");
    }
    const double reaction = support(s), total_weight = weight(s, r);
    check(complete == 320 && row.active_contacts >= 4 && tail < .001 * peak &&
              std::abs(reaction - total_weight) < .025 * total_weight,
          "flat cushion retains contact and settles with correct reaction");
    std::cout << "Ring-down " << complete << " contacts " << row.active_contacts << " peak/final kinetic " << peak
              << '/' << tail << " depth " << depth << " support/weight " << reaction << '/' << total_weight << '\n';
}

void concave_wedge() {
    auto f = brick(2, 1, {1, .38, 1}, true);
    f.pins.fill(true);
    constexpr double slope = .25, depth = .001;
    for (auto& p : f.x)
        if (p.y > 0) p.y += slope * std::abs(p.x - .5);
    auto s = f.create();
    const auto faces = surface(s);
    auto c = create(s);
    const Vec3 half{.10, .09, .075}, diagonal = half / length(half);
    const auto q = *from_axis_angle(cross(diagonal, -up), std::acos(dot(diagonal, -up)));
    const Vec3 corner{.5, .38 - depth, .42};
    const double projection = slope * depth / (1 + slope * slope);
    check(inside(s, corner) && closest(s, faces, corner).distance > 1e-6, "dead-zone corner is strictly buried");
    for (double side : {-1., 1.}) {
        const Vec3 outward = *normalized(Vec3{-side * slope, 1, 0});
        const Vec3 projected = corner - dot(corner - Vec3{.5, .38, .42}, outward) * outward;
        // On either triangle meeting this seam, all off-seam vertices have
        // transverse distance .5, so their summed weight is signed x / .5.
        check(side * (projected.x - .5) / .5 < -8 * 64 * std::numeric_limits<double>::epsilon(),
              "orthogonal projection falls outside its closed seam triangle");
    }
    auto r = box_body(corner - lowest_corner(half, q), half, .19, {}, q);
    const auto o = box_options(.0003);
    constexpr double dt = .0045;
    check(step(c, s, r, Box(half), 0, dt, o).status == Status::IndeterminateGeometry,
          "buried V-seam has no certified orthogonal exit");
    constexpr double shift = .008;
    r.position.x += shift;
    r.position.y += slope * shift;
    r.accumulated_force = -r.mass_properties.mass() * g * up;
    const auto old = r;
    const auto resolved = step(c, s, r, Box(half), 0, dt, o);
    if (stepped(resolved, "lateral shift outside V dead zone recovers")) {
        const Vec3 reaction = linear_balance(old, r, dt), normal = *normalized(Vec3{-slope, 1, 0});
        const auto p = r.position + lowest_corner(half, r.orientation);
        const auto w = closest(s, faces, p);
        check(resolved.active_contacts == 1 && near(reaction, dot(reaction, normal) * normal, .001) &&
                  near(angular_balance(old, r, dt), cross(p + w.arm - r.position, reaction), .001),
              "shifted V contact satisfies independent force and torque");
        check(box_depth(s, faces, r, half) <= o.gap_tolerance + 1e-12,
              "shifted V contact passes independent geometry");
    }
    std::cout << "Concave wedge projection overrun " << projection << " shifted status " << int(resolved.status)
              << '\n';
}

} // namespace
int main() {
    const auto start = std::chrono::steady_clock::now();
    try {
        sliding();
        creep();
        rolling();
        translation_and_symmetry();
        directional_mtd();
        budget_recovery();
        ring_down_box();
        concave_wedge();
    } catch (const std::exception& e) {
        check(false, e.what());
    }
    const auto time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << checks - failures << '/' << checks << " checks; " << steps << " steps; " << rollbacks
              << " rollbacks; " << step_allocations << " step allocations; " << time << " s\n";
    return failures != 0;
}
