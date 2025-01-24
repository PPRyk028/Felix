#include "physics/softbody/soft_body.h"

#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <numbers>
#include <optional>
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
    if (void* storage = std::malloc(std::max(size, std::size_t{1}))) return storage;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* storage) noexcept { std::free(storage); }
void operator delete[](void* storage) noexcept { ::operator delete(storage); }
void operator delete(void* storage, std::size_t) noexcept { ::operator delete(storage); }
void operator delete[](void* storage, std::size_t) noexcept { ::operator delete[](storage); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
    size = std::max(size, std::size_t{1});
#ifdef _WIN32
    if (void* storage = _aligned_malloc(size, align)) return storage;
#else
    const std::size_t padding = (align - size % align) % align;
    if (size <= std::numeric_limits<std::size_t>::max() - padding)
        if (void* storage = std::aligned_alloc(align, size + padding)) return storage;
#endif
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* storage, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(storage);
#else
    std::free(storage);
#endif
}
void operator delete[](void* storage, std::align_val_t alignment) noexcept { ::operator delete(storage, alignment); }
void operator delete(void* storage, std::size_t, std::align_val_t a) noexcept { ::operator delete(storage, a); }
void operator delete[](void* storage, std::size_t, std::align_val_t a) noexcept { ::operator delete[](storage, a); }

namespace {
using namespace physics::math;
using namespace physics::softbody;
using Create = SoftBodyCreateStatus;
using Step = SoftBodyStepStatus;
using Field = std::vector<Vec3>;

constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr std::array<Vec3, 3> axes{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
constexpr SoftBodyMaterial material{20, .3, 2};
constexpr SoftBodyStepOptions zero_budget{1e-8, 1e-7, 0, 0, 0};
int checks = 0, failures = 0, calls = 0;
std::size_t creation_allocations = 0, step_allocations = 0;

void check(bool ok, std::string_view label) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cerr << "FAIL " << label << '\n';
    }
}

double norm(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }
bool near(Vec3 a, Vec3 b, double tol) { return norm(a - b) <= tol; }
bool same_bytes(std::span<const Vec3> a, std::span<const Vec3> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

struct Mesh { Field x; std::vector<TetrahedronIndices> t; };

Mesh unit_tet() { return {{{}, axes[0], axes[1], axes[2]}, {{0, 1, 2, 3}}}; }

Mesh kuhn(std::size_t nx, std::size_t ny, std::size_t nz) {
    Mesh mesh;
    auto node = [&](std::size_t i, std::size_t j, std::size_t k) { return (i * (ny + 1) + j) * (nz + 1) + k; };
    for (std::size_t i = 0; i <= nx; ++i)
        for (std::size_t j = 0; j <= ny; ++j)
            for (std::size_t k = 0; k <= nz; ++k)
                mesh.x.push_back({double(i) / 2, double(j) / 2, double(k) / 2});
    for (std::size_t i = 0; i < nx; ++i) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t k = 0; k < nz; ++k) {
                std::array<std::size_t, 3> order{0, 1, 2};
                do {
                    std::array ijk{i, j, k};
                    TetrahedronIndices tet{};
                    tet[0] = node(i, j, k);
                    for (std::size_t a = 0; a < 3; ++a) {
                        ++ijk[order[a]];
                        tet[a + 1] = node(ijk[0], ijk[1], ijk[2]);
                    }
                    if (dot(cross(axes[order[0]], axes[order[1]]), axes[order[2]]) < 0) std::swap(tet[1], tet[2]);
                    mesh.t.push_back(tet);
                } while (std::next_permutation(order.begin(), order.end()));
            }
        }
    }
    return mesh;
}

SoftBody make(const Mesh& mesh, SoftBodyMaterial m = material, std::span<const bool> pins = {}) {
    const auto before = allocations;
    auto result = create_soft_body(mesh.x, mesh.t, m, pins);
    creation_allocations += allocations - before;
    if (result.status != Create::Created || !result.body) throw std::runtime_error("valid fixture failed creation");
    return std::move(*result.body);
}

struct State {
    Field x, v, force;
    explicit State(const SoftBody& body)
        : x(body.positions().begin(), body.positions().end()), v(body.velocities().begin(), body.velocities().end()),
          force(body.forces().begin(), body.forces().end()) {}
};

SoftBodyStepResult advance(SoftBody& body, double h, const SoftBodyStepOptions& options = {}) {
    const State saved(body);
    const auto before = allocations;
    const auto result = body.step(h, options);
    const auto count = allocations - before;
    ++calls;
    step_allocations += count;
    check(count == 0, "step allocates nothing");
    if (result.status == Step::Stepped) {
        bool pinned_preserved = true, cleared = true;
        for (std::size_t i = 0; i < body.node_count(); ++i) {
            if (body.is_pinned(i)) {
                pinned_preserved &= std::memcmp(&body.positions()[i], &saved.x[i], sizeof(Vec3)) == 0;
                pinned_preserved &= std::memcmp(&body.velocities()[i], &saved.v[i], sizeof(Vec3)) == 0;
            }
            cleared &= norm(body.forces()[i]) == 0;
        }
        check(pinned_preserved, "successful step preserves pinned bytes");
        check(cleared, "successful step consumes pending forces");
    } else {
        check(same_bytes(body.positions(), saved.x), "failed step preserves positions");
        check(same_bytes(body.velocities(), saved.v), "failed step preserves velocities");
        check(same_bytes(body.forces(), saved.force), "failed step preserves forces");
    }
    return result;
}

Mat3 columns(Vec3 a, Vec3 b, Vec3 c) { return Mat3{{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}}; }
Vec3 col(const Mat3& m, std::size_t i) { return {m(0, i), m(1, i), m(2, i)}; }
Mat3 cofactor(const Mat3& m) {
    return columns(cross(col(m, 1), col(m, 2)), cross(col(m, 2), col(m, 0)), cross(col(m, 0), col(m, 1)));
}
double det(const Mat3& m) { return dot(col(m, 0), cross(col(m, 1), col(m, 2))); }
Mat3 edges(std::span<const Vec3> x, const TetrahedronIndices& tet) {
    return columns(x[tet[1]] - x[tet[0]], x[tet[2]] - x[tet[0]], x[tet[3]] - x[tet[0]]);
}

struct Reference {
    double volume;
    Mat3 inverse;
    std::array<Vec3, 4> gradient;
};

Reference reference(std::span<const Vec3> x, const TetrahedronIndices& tet) {
    const Mat3 dm = edges(x, tet);
    const double j = det(dm);
    const Mat3 cof = cofactor(dm);
    const Vec3 b = col(cof, 0) / j, c = col(cof, 1) / j, d = col(cof, 2) / j;
    return {j / 6, transpose(columns(b, c, d)), {-(b + c + d), b, c, d}};
}

// Direct textbook Eq. 14 derivative, without the production near-rest expansions.
Mat3 piola(const Mat3& f, SoftBodyMaterial m) {
    const double mu = m.youngs_modulus / (2 * (1 + m.poisson_ratio));
    const double bulk = m.youngs_modulus / (3 * (1 - 2 * m.poisson_ratio));
    const double mubar = 4 * mu / 3, lbar = bulk + mu / 6;
    const double alpha = 1 + mu / lbar;
    double ic = 0;
    for (std::size_t j = 0; j < 3; ++j) ic += dot(col(f, j), col(f, j));
    const double a = mubar * (1 - 1 / (ic + 1)), b = lbar * (det(f) - alpha);
    const Mat3 cof = cofactor(f);
    return columns(a * col(f, 0) + b * col(cof, 0), a * col(f, 1) + b * col(cof, 1),
                   a * col(f, 2) + b * col(cof, 2));
}

Field internal(const SoftBody& body, std::span<const Vec3> x) {
    Field force(x.size());
    for (const auto& tet : body.tetrahedra()) {
        const auto ref = reference(body.rest_positions(), tet);
        const auto p = piola(edges(x, tet) * ref.inverse, body.material());
        for (std::size_t i = 0; i < 4; ++i) force[tet[i]] = force[tet[i]] - (ref.volume * (p * ref.gradient[i]));
    }
    return force;
}

Field audit(const SoftBody& body, double h, const State& before, const SoftBodyStepResult& result,
            const SoftBodyStepOptions& opt, double oracle_roundoff) {
    check(result.status == Step::Stepped, "independent residual audit reached a committed step");
    if (result.status != Step::Stepped) {
        std::cerr << "step status " << int(result.status) << ", residual " << result.force_residual
                  << ", iterations " << result.outer_iterations << '/' << result.cg_iterations
                  << ", backtracks " << result.line_search_backtracks << '\n';
        return Field(body.node_count());
    }
    const auto force = internal(body, body.positions());
    Field residual(body.node_count()), predictor = before.x, applied(body.node_count());
    double pub_norm = 0, force_ref = 0;
    for (std::size_t i = 0; i < body.node_count(); ++i) {
        if (body.is_pinned(i)) continue;
        const double m = body.masses()[i];
        applied[i] = m * body.gravity() + before.force[i];
        predictor[i] = predictor[i] + (h * before.v[i] + (h * h) * (applied[i] / m));
        residual[i] = (m / h) * (body.velocities()[i] - before.v[i]) - applied[i] - force[i];
        pub_norm = std::max(pub_norm, norm(residual[i]));
        force_ref = std::max(force_ref, norm(applied[i]));
        check(near(body.velocities()[i], (body.positions()[i] - before.x[i]) / h, 0),
              "committed velocity comes from rounded position increment");
    }
    const auto initial = internal(body, predictor);
    for (std::size_t i = 0; i < body.node_count(); ++i)
        if (!body.is_pinned(i)) force_ref = std::max(force_ref, norm(initial[i]));
    const double tolerance = opt.absolute_force_tolerance + opt.relative_force_tolerance * force_ref;
    check(std::abs(pub_norm - result.force_residual) <= oracle_roundoff, "independent published residual agrees");
    check(pub_norm <= tolerance + oracle_roundoff && result.force_residual <= tolerance + oracle_roundoff,
          "published residual meets independently reconstructed load tolerance");
    return residual;
}

void creation() {
    const auto mesh = unit_tet();
    auto status = [&](SoftBodyMaterial law) { return create_soft_body(mesh.x, mesh.t, law).status; };
    for (double nu : {.3, .49, -.5, -.9}) check(status({20, nu, 2}) == Create::Created, "admissible material");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (auto m : {SoftBodyMaterial{0, .3, 2}, {-1, .3, 2}, {inf, .3, 2}, {nan, .3, 2},
                   {20, -1, 2}, {20, .5, 2}, {20, nan, 2}, {20, inf, 2},
                   {20, .3, 0}, {20, .3, -1}, {20, .3, inf}, {20, .3, nan}})
        check(status(m) == Create::InvalidMaterial, "invalid material");
    for (auto m : {SoftBodyMaterial{20, std::nextafter(.5, 0.0), 2}, {20, std::nextafter(-1.0, 0.0), 2},
                   {std::numeric_limits<double>::max(), .49, 2}, {20, .3, std::numeric_limits<double>::denorm_min()}})
        check(status(m) == Create::NumericalFailure, "unrepresentable constitutive or mass scale");
    auto bad = mesh;
    check(create_soft_body({}, mesh.t, material).status == Create::InvalidMesh, "empty vertices");
    check(create_soft_body(mesh.x, {}, material).status == Create::InvalidMesh, "empty elements");
    const std::array wrong_pins{true};
    check(create_soft_body(mesh.x, mesh.t, material, wrong_pins).status == Create::InvalidMesh, "short pin array");
    bad.t[0][3] = 4;
    check(create_soft_body(bad.x, bad.t, material).status == Create::InvalidMesh, "invalid index");
    bad.t[0][3] = 2;
    check(create_soft_body(bad.x, bad.t, material).status == Create::InvalidMesh, "duplicate index");
    bad = mesh;
    bad.x.push_back({});
    check(create_soft_body(bad.x, bad.t, material).status == Create::InvalidMesh, "orphan vertex");
    bad = mesh;
    bad.x[3] = {nan, 0, 1};
    check(create_soft_body(bad.x, bad.t, material).status == Create::InvalidMesh, "nonfinite rest vertex");
    for (double height : {-1., 0., 1e-13, 1.5e-7, 2e-7}) {
        for (Quat q : {Quat{}, *from_axis_angle(axes[2], std::numbers::pi / 4),
                       *from_axis_angle({1, 2, -3}, .73)}) {
            bad = mesh;
            bad.x[3].z = height;
            for (auto& x : bad.x) x = rotate(q, x);
            check(create_soft_body(bad.x, bad.t, material).status ==
                      (height == 2e-7 ? Create::Created : Create::DegenerateElement),
                  "SE(3)-invariant rest conditioning and orientation");
        }
    }
    const auto allocations_before = creation_allocations;
    auto body = make(mesh);
    check(creation_allocations > allocations_before, "allocation counter positive control");
    check(body.node_count() == 4 && body.element_count() == 1, "mesh observers");
    for (double m : body.masses()) check(std::abs(m - material.density / 24) <= eps, "unit tet lumped mass");
    bool threw = false;
    try { (void)body.is_pinned(4); } catch (const std::out_of_range&) { threw = true; }
    check(threw, "pin observer bounds");
    std::optional<SoftBody> moved(std::move(body));
    check(advance(*moved, .1, zero_budget).status == Step::Stepped, "step after move construction");
    std::vector<SoftBody> bodies;
    bodies.push_back(std::move(*moved));
    bodies.push_back(make(mesh));
    body = std::move(bodies.front());
    check(advance(body, .1, zero_budget).status == Step::Stepped, "step after vector relocation and move assignment");
}

void equilibrium_and_motion() {
    const auto tet = unit_tet(), cube = kuhn(1, 1, 1), large_cube = kuhn(2, 2, 2);
    const Quat q = *from_axis_angle({1, -2, 3}, .71);
    for (const auto* mesh : {&tet, &cube}) {
        auto body = make(*mesh);
        auto stationary = [&] {
            const State state(body);
            const auto r = advance(body, .1, zero_budget);
            check(r.status == Step::Stepped && r.outer_iterations == 0 && r.cg_iterations == 0 &&
                      r.line_search_backtracks == 0 && r.clamped_hessian_evaluations == 0,
                  "stress-free predictor needs no solver budget");
            check(same_bytes(body.positions(), state.x) && same_bytes(body.velocities(), state.v),
                  "stress-free pose and velocity unchanged");
        };
        stationary();
        const double longest = mesh == &tet ? std::sqrt(2.) : std::sqrt(3.) / 2;
        for (double factor : {.99, 1., 1.01}) {
            const Vec3 t = rotate(q, (factor * longest) * axes[0]);
            for (std::size_t i = 0; i < body.node_count(); ++i) body.positions()[i] = t + rotate(q, mesh->x[i]);
            stationary();
        }
    }

    constexpr std::array all_pinned{true, true, true, true};
    auto pinned = make(tet, material, all_pinned);
    pinned.positions()[0].x = -0.0;
    pinned.velocities()[0].z = -0.0;
    pinned.forces()[0] = {1, 2, 3};
    const auto all = advance(pinned, std::numeric_limits<double>::max(), zero_budget);
    check(all.status == Step::Stepped && all.force_residual == 0 && all.outer_iterations == 0 &&
              all.cg_iterations == 0 && all.line_search_backtracks == 0 && all.clamped_hessian_evaluations == 0,
          "all-pinned path precedes predictor arithmetic");

    auto falling = make(cube);
    falling.set_gravity({1, -9.81, .5});
    falling.forces()[7] = {.12, .08, -.05};
    Vec3 center{}, speed{}, net{};
    double mass = 0;
    for (std::size_t i = 0; i < falling.node_count(); ++i) {
        mass += falling.masses()[i];
        center = center + (falling.masses()[i] * falling.positions()[i]);
        net = net + (falling.forces()[i]);
    }
    center = center / mass;
    constexpr double h = .045;
    for (int i = 0; i < 4; ++i) {
        speed = speed + (h * (falling.gravity() + net / mass));
        center = center + (h * speed);
        net = {};
        const State before(falling);
        const auto r = advance(falling, h);
        audit(falling, h, before, r, {}, 4e-14);
        Vec3 x{}, v{};
        for (std::size_t j = 0; j < falling.node_count(); ++j) {
            x = x + (falling.masses()[j] * falling.positions()[j]);
            v = v + (falling.masses()[j] * falling.velocities()[j]);
        }
        check(near(x / mass, center, 8e-9) && near(v / mass, speed, 1e-7),
              "velocity-first COM trajectory and one-shot force");
    }

    for (const auto* mesh : {&tet, &cube, &large_cube}) {
        auto body = make(*mesh);
        const Vec3 shift = mesh == &large_cube ? Vec3{0, .84, 0} : Vec3{};
        bool near_branch = false, far_branch = false;
        for (std::size_t i = 0; i < body.node_count(); ++i) {
            const auto x = mesh->x[i];
            body.positions()[i] = mesh == &large_cube ? shift + rotate(q, x) : x;
            body.velocities()[i] = cross(Vec3{.08, -.11, .23}, x) + .03 * x;
        }
        body.positions().back().z += mesh == &tet ? 1e-8 : .002;
        if (mesh == &large_cube) {
            for (const auto& t : mesh->t) {
                const double displacement = length(body.positions()[t[0]] - mesh->x[t[0]]);
                near_branch |= displacement < std::sqrt(3.) / 2;
                far_branch |= displacement > std::sqrt(3.) / 2;
            }
            check(near_branch && far_branch, "deforming mesh spans both strain branches");
        }
        if (mesh == &tet) {
            std::fill(body.velocities().begin(), body.velocities().end(), Vec3{});
        }
        const SoftBodyStepOptions opts{mesh == &tet ? 2e-11 : 1e-9, 1e-9};
        const State before(body);
        const auto r = advance(body, h, opts);
        const auto residual = audit(body, h, before, r, opts, 5e-14);
        check(r.outer_iterations > 0, "elastic deformation activates Newton");
        const auto forces = internal(body, body.positions());
        Vec3 dp{}, dl{}, dp_expected{}, dl_expected{};
        for (std::size_t i = 0; i < body.node_count(); ++i) {
            const Vec3 v = body.velocities()[i];
            const double m = body.masses()[i];
            dp = dp + (m * (v - before.v[i]));
            dl = dl + (m * (cross(body.positions()[i], v) - cross(before.x[i], before.v[i])));
            dp_expected = dp_expected + (h * residual[i]);
            dl_expected = dl_expected + (h * cross(before.x[i], residual[i]) - h * h * cross(v, forces[i]));
        }
        check(near(dp, dp_expected, 2e-13), "free-body linear momentum residual identity");
        check(near(dl, dl_expected, 2e-13), "free-body angular momentum residual identity");
    }

    auto far = make(cube);
    for (std::size_t i = 0; i < far.node_count(); ++i) {
        far.positions()[i] = far.positions()[i] + (Vec3{1e6, -2e6, 3e6});
        far.velocities()[i] = {.1, -.04, .03};
    }
    far.positions().back().z += .002;
    const State before(far);
    const SoftBodyStepOptions far_opt{2e-6, 1e-7};
    const auto far_result = advance(far, h, far_opt);
    audit(far, h, before, far_result, far_opt, 1e-13);
}

double component(Vec3 v, std::size_t i) { return dot(v, axes[i]); }

Field boundary_traction(const Mesh& mesh, const Mat3& p) {
    Field loads(mesh.x.size());
    for (const auto& tet : mesh.t) {
        for (std::size_t omitted = 0; omitted < 4; ++omitted) {
            std::array<std::size_t, 3> face{};
            for (std::size_t k = 0, j = 0; k < 4; ++k) if (k != omitted) face[j++] = tet[k];
            const Vec3 a = mesh.x[face[0]], b = mesh.x[face[1]], c = mesh.x[face[2]];
            const Vec3 area = .5 * cross(b - a, c - a);
            for (std::size_t k = 0; k < 3; ++k) {
                const double coord = component(a, k);
                if ((coord != 0 && coord != 1) || coord != component(b, k) || coord != component(c, k)) continue;
                const Vec3 traction = p * (((coord == 0 ? -1 : 1) * std::abs(component(area, k))) * axes[k]);
                for (auto j : face) loads[j] = loads[j] + (traction / 3);
            }
        }
    }
    return loads;
}

void affine_patch() {
    const auto mesh = kuhn(2, 2, 2);
    const Mat3 general{{{1.04, -.12, .05}, {.1, .94, .08}, {-.06, .04, 1.08}}};
    constexpr SoftBodyStepOptions opt{2e-10, 1e-10};
    constexpr double h = .1;
    for (double nu : {.3, -.5}) {
        auto law = material;
        law.poisson_ratio = nu;
        for (const Mat3& f : {general, Mat3::diagonal({1.0001, 1 - nu * .0001, 1 - nu * .0001})}) {
            auto body = make(mesh, law);
            const Field loads = boundary_traction(mesh, piola(f, law));
            for (std::size_t i = 0; i < mesh.x.size(); ++i) {
                body.positions()[i] = f * mesh.x[i];
                body.forces()[i] = loads[i];
            }
            const auto elastic = internal(body, body.positions());
            check(norm(elastic[13]) < 4e-15 && norm(loads[13]) == 0, "constant-stress interior force cancels");
            for (std::size_t i = 0; i < mesh.x.size(); ++i)
                if (i != 13) check(norm(elastic[i] + loads[i]) < 8e-15, "analytic boundary traction balances elasticity");
            const State before(body);
            const auto r = advance(body, h, opt);
            audit(body, h, before, r, opt, 2e-14);
            check(r.outer_iterations >= 1, "nonzero traction activates equilibrium recovery");
            const double mass = *std::min_element(body.masses().begin(), body.masses().end());
            const double displacement_bound = 4 * (opt.absolute_force_tolerance + 2 * opt.relative_force_tolerance) * h * h / mass;
            for (std::size_t i = 0; i < mesh.x.size(); ++i)
                check(near(body.positions()[i], before.x[i], displacement_bound) &&
                          norm(body.velocities()[i]) <= displacement_bound / h,
                      "affine equilibrium recovered within load tolerance");
        }
    }
}

Field hooke(const SoftBody& body, const Field& displacement) {
    Field gradient(displacement.size());
    const auto m = body.material();
    const double mu = m.youngs_modulus / (2 * (1 + m.poisson_ratio));
    const double lambda = 2 * mu * m.poisson_ratio / (1 - 2 * m.poisson_ratio);
    for (const auto& t : body.tetrahedra()) {
        const auto ref = reference(body.rest_positions(), t);
        const auto a = edges(displacement, t) * ref.inverse;
        const double tr = a(0, 0) + a(1, 1) + a(2, 2);
        Mat3 sigma = Mat3::diagonal({lambda * tr, lambda * tr, lambda * tr});
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) sigma(i, j) += mu * (a(i, j) + a(j, i));
        for (std::size_t a = 0; a < 4; ++a) gradient[t[a]] = gradient[t[a]] + (ref.volume * (sigma * ref.gradient[a]));
    }
    return gradient;
}

Field solve_hooke_cube(const SoftBody& body, const Field& load, double h) {
    constexpr std::size_t n = 12;
    std::array<std::array<double, n + 1>, n> system{};
    for (std::size_t col = 0; col < n; ++col) {
        Field direction(8);
        direction[4 + col / 3] = axes[col % 3];
        const auto k = hooke(body, direction);
        for (std::size_t row = 0; row < n; ++row) system[row][col] = component(k[4 + row / 3], row % 3);
        system[col][col] += body.masses()[4 + col / 3] / (h * h);
        system[col][n] = component(load[4 + col / 3], col % 3);
    }
    for (std::size_t k = 0; k < n; ++k) {
        auto& pivot = system[k];
        const double diagonal = pivot[k];
        for (std::size_t j = k; j <= n; ++j) pivot[j] /= diagonal;
        for (std::size_t i = 0; i < n; ++i) {
            if (i == k) continue;
            const double multiplier = system[i][k];
            for (std::size_t j = k; j <= n; ++j) system[i][j] -= multiplier * pivot[j];
        }
    }
    Field x(8);
    for (std::size_t i = 0; i < n; ++i) x[4 + i / 3] = x[4 + i / 3] + (system[i][n] * axes[i % 3]);
    return x;
}

void small_strain() {
    const auto cube = kuhn(1, 1, 1);
    constexpr std::array pins{true, true, true, true, false, false, false, false};
    constexpr SoftBodyStepOptions opt{1e-13, 1e-11};
    constexpr double h = .15;
    Field load(8);
    for (std::size_t i = 4; i < 8; ++i) load[i] = {.2, -.45, double(i) * .07};
    for (double nu : {.3, -.6}) {
        auto law = material;
        law.poisson_ratio = nu;
        const auto linear = solve_hooke_cube(make(cube, law, pins), load, h);
        double previous = 0;
        for (double scale : {.01, .001, .0001}) {
            auto body = make(cube, law, pins);
            for (std::size_t i = 0; i < load.size(); ++i) body.forces()[i] = scale * load[i];
            const State before(body);
            const auto r = advance(body, h, opt);
            audit(body, h, before, r, opt, 2e-14);
            double error = 0;
            for (std::size_t i = 0; i < load.size(); ++i)
                error = std::max(error, norm((body.positions()[i] - cube.x[i]) - scale * linear[i]));
            if (!(error > 0 && error < .1 * scale * scale))
                std::cerr << "Hooke nu " << nu << ", load " << scale << ", scaled error " << error / (scale * scale) << '\n';
            check(error > 0 && error < .1 * scale * scale, "nonlinear displacement approaches Hooke solution");
            if (previous > 0) check(error > .007 * previous && error < .014 * previous, "quadratic linearization error");
            previous = error;
        }
    }
}

void cantilever_and_inversion() {
    const auto beam = kuhn(4, 2, 2);
    std::array<bool, 45> pins{};
    std::fill_n(pins.begin(), 9, true);
    constexpr double h = 2e-4;
    for (double e : {1e5, 1e7}) {
        for (double nu : {.3, .49}) {
            for (double g : {9.81, .5}) {
                auto body = make(beam, {e, nu, 2}, pins);
                body.set_gravity({0, -g, 0});
                const State before(body);
                const SoftBodyStepOptions opt{1.5e-8, 1e-9};
                const auto r = advance(body, h, opt);
                audit(body, h, before, r, opt, 4e-9);
                check(r.outer_iterations > 0 && body.positions().back().y < before.x.back().y,
                      "stiff clamped beam responds to gravity, including micro-deflection");
                check(r.force_residual <= 2e-8, "high stiffness does not set the force tolerance");
            }
        }
    }

    const auto mesh = unit_tet();
    const SoftBodyMaterial law{2.5, .25, 1};
    constexpr std::array reflected_pins{true, false, true, false};
    auto reflected = make(mesh, law, reflected_pins);
    reflected.positions()[3].z = -1;
    const State before(reflected);
    const SoftBodyStepOptions opt{1e-9, 1e-9};
    const auto r = advance(reflected, .04, opt);
    audit(reflected, .04, before, r, opt, 3e-14);
    check(det(edges(reflected.positions(), mesh.t[0])) < 0, "small step can reach inverted stationarity");
    check(r.clamped_hessian_evaluations > int(reflected.element_count()), "clamp count accumulates across outer iterations");

    const std::array folded_pins{true, false, false, false};
    auto folded = make(mesh, law, folded_pins);
    const Mat3 f{{{.13, 0, .02}, {.012, .1, 0}, {0, .007, -.1}}};
    for (std::size_t i = 0; i < mesh.x.size(); ++i) folded.positions()[i] = f * mesh.x[i];
    check(det(edges(folded.positions(), mesh.t[0])) < 0, "moderate-step fixture starts inverted");
    int clamped = 0;
    for (int i = 0; i < 6; ++i) {
        const State old(folded);
        const auto step = advance(folded, .22, opt);
        audit(folded, .22, old, step, opt, 3e-14);
        clamped += step.clamped_hessian_evaluations;
    }
    check(clamped > 0 && det(edges(folded.positions(), mesh.t[0])) > 0, "moderate repeated steps unfold this fixture");
}

void atomic_failures() {
    const auto mesh = unit_tet();
    constexpr std::array pins{true, false, false, false};
    auto body = make(mesh, material, pins);
    body.positions()[1] = {1.12, .02, .03};
    body.positions()[2] = {-.07, .81, .1};
    body.forces()[0] = {1, 0, 0};
    body.forces()[2] = {-1, .4, .2};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double dt : {0., -1., inf, nan}) check(advance(body, dt).status == Step::InvalidInput, "invalid dt");
    body.set_gravity({0, inf, 0});
    check(advance(body, .1).status == Step::InvalidInput, "invalid gravity");
    body.set_gravity({});
    for (const auto& opt : {SoftBodyStepOptions{-1, 0}, {0, -1}, {nan, 0}, {0, inf},
                            {0, 0, -1, 0, 0}, {0, 0, 0, -1, 0}, {0, 0, 0, 0, -1}})
        check(advance(body, .1, opt).status == Step::InvalidInput, "invalid tolerance or budget");
    for (auto field : {body.positions(), body.velocities(), body.forces()}) {
        const Vec3 old = field[1];
        field[1].x = nan;
        check(advance(body, .1).status == Step::InvalidInput, "nonfinite nodal input");
        field[1] = old;
    }
    body.positions()[0].z = eps;
    check(advance(body, .1).status == Step::InvalidInput, "displaced pin");
    body.positions()[0] = {};
    body.velocities()[0].x = std::numeric_limits<double>::denorm_min();
    check(advance(body, .1).status == Step::InvalidInput, "nonzero pin velocity");
    body.velocities()[0] = {};
    struct Budget { SoftBodyStepOptions options; int outer, cg; };
    for (const Budget& b : {Budget{{0, 0, 0, 256, 24}, 0, 0}, {{0, 0, 1, 256, 24}, 1, -1},
                            {{0, 0, 64, 0, 24}, 1, 0}, {{0, 0, 64, 1, 24}, 1, 1},
                            {{0, 0, 64, 256, 0}, 1, -1}}) {
        const auto r = advance(body, .1, b.options);
        check(r.status == Step::NoConvergence && r.outer_iterations == b.outer &&
                  (b.cg < 0 ? r.cg_iterations > 0 : r.cg_iterations == b.cg), "budget exhausts on demand");
        if (b.options.max_outer_iterations == 1)
            check(r.force_residual < 1, "one outer iteration reduces residual before exhausting budget");
    }
    check(advance(body, std::numeric_limits<double>::max()).status == Step::NumericalFailure, "dt squared overflow");
    check(advance(body, std::numeric_limits<double>::denorm_min()).status == Step::NumericalFailure, "dt squared underflow");
    body.velocities()[1].x = std::numeric_limits<double>::max();
    check(advance(body, 2).status == Step::NumericalFailure, "predictor velocity overflow");

    auto far = make(mesh);
    for (std::size_t i = 0; i < far.node_count(); ++i) {
        far.positions()[i] = far.positions()[i] + (Vec3{1e6, -2e6, 3e6});
        far.velocities()[i].x = 1e-10;
    }
    const auto r = advance(far, .01, {0, 0, 64, 256, 24});
    check(r.status == Step::NoConvergence && r.outer_iterations == 0 && r.force_residual == 0,
          "zero scratch residual cannot certify a sub-ULP published displacement");
    check(advance(far, .01).status == Step::Stepped, "relaxed retry succeeds after precision failure");
}


std::size_t plane_allocations = 0;

bool register_plane(SoftBody& body, const SoftBodyPlane& plane) {
    const auto before = allocations;
    const bool result = body.add_plane(plane);
    plane_allocations += allocations - before;
    return result;
}

double gap(const SoftBodyPlane& plane, Vec3 x) { return dot(x - plane.point, plane.normal); }

void plane_management_and_failures() {
    const auto mesh = unit_tet();
    auto body = make(mesh);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const SoftBodyPlane& plane : {SoftBodyPlane{{nan, 0, 0}}, {{}, {0, inf, 0}},
            {{}, {0, 1 + 64 * eps, 0}}, {{}, {}}, {{}, axes[1], -.1}, {{}, axes[1], inf}, {{}, axes[1], nan}}) {
        const auto before = allocations;
        check(!body.add_plane(plane) && body.plane_count() == 0 && allocations == before, "invalid plane is atomic");
    }
    const SoftBodyPlane floor{{0, -1, 0}, axes[1], .2}, wall{{-1, 0, 0}, axes[0]};
    const auto before = allocations;
    check(register_plane(body, floor) && register_plane(body, wall) && allocations > before, "registration grows workspace");
    check(body.plane_count() == 2 && body.planes()[0].friction == .2 &&
              near(body.planes()[1].point, wall.point, 0), "plane observer preserves order and data");

    const SoftBodyStepOptions no_work{1e-8, 1e-7, 0, 0, 0, 1e-6, 1e-3, 0};
    auto moved = std::move(body);
    const auto separated = advance(moved, .05, no_work);
    check(separated.status == Step::Stepped && separated.contact_passes == 0 && separated.outer_iterations == 0 &&
              separated.max_penetration == 0, "separated registered planes need no solver budget after move construction");
    body = std::move(moved);
    const auto retained = allocations;
    body.clear_planes();
    check(body.planes().empty() && allocations == retained, "clear retains capacity");
    const auto no_planes = advance(body, .05, no_work);
    check(no_planes.status == Step::Stepped && no_planes.contact_passes == 0 && no_planes.max_penetration == 0,
          "cleared body follows the zero-plane path");
    const auto cleared = allocations;
    check(register_plane(body, floor) && register_plane(body, wall) && allocations == cleared,
          "re-registration within capacity allocates nothing");
    check(advance(body, .05, no_work).status == Step::Stepped, "step after move assignment and re-registration");

    for (bool all : {false, true}) {
        const std::array pins{true, all, all, all};
        auto pinned = make(mesh, material, pins);
        pinned.forces()[0] = {7, 8, 9};
        check(register_plane(pinned, {{0, .01, 0}}), "register infeasible pin plane");
        check(advance(pinned, .1).status == Step::InvalidInput, "pinned penetration is invalid before all-pinned exit");
        if (!all) continue;
        pinned.clear_planes();
        check(register_plane(pinned, {{0, 5e-7, 0}}), "register feasible pin plane with tolerated gap");
        const auto pass = advance(pinned, std::numeric_limits<double>::max(), no_work);
        check(pass.status == Step::Stepped && pass.contact_passes == 0 && pass.force_residual == 0 &&
                  pass.max_penetration == 5e-7, "all-pinned fast path reports pinned penetration before predictor");
    }

    body.forces()[0] = {.1, .2, .3};
    for (const auto& opt : {SoftBodyStepOptions{1e-8, 1e-7, 64, 256, 24, -1},
            {1e-8, 1e-7, 64, 256, 24, inf}, {1e-8, 1e-7, 64, 256, 24, 1e-6, 0},
            {1e-8, 1e-7, 64, 256, 24, 1e-6, nan}, {1e-8, 1e-7, 64, 256, 24, 1e-6, inf},
            {1e-8, 1e-7, 64, 256, 24, 1e-6, -1}, {1e-8, 1e-7, 64, 256, 24, 1e-6, 1e-3, -1}}) {
        check(advance(body, .01, opt).status == Step::InvalidInput, "invalid contact options preserve state");
    }
    body.clear_planes();
    check(register_plane(body, {}), "register floor for exhausted contact budget");
    body.set_gravity({0, -9.81, 0});
    for (int limit : {0, 1}) {
        SoftBodyStepOptions opt;
        opt.max_contact_passes = limit;
        opt.gap_tolerance = 1e-9;
        const auto exhausted = advance(body, .05, opt);
        check(exhausted.status == Step::NoConvergence && exhausted.contact_passes == limit &&
                  (limit == 0 || exhausted.max_penetration > opt.gap_tolerance),
              "active contact exhausts the zero/one-pass budget atomically");
    }
    check(advance(body, std::numeric_limits<double>::max()).status == Step::NumericalFailure,
          "contact timestep overflow preserves pending forces");

    auto active = std::move(body);
    body = std::move(active);
    SoftBodyStepOptions one_pass;
    one_pass.max_contact_passes = 1;
    one_pass.gap_tolerance = .01;
    const auto accepted = advance(body, .05, one_pass);
    check(accepted.status == Step::Stepped && accepted.contact_passes == 1 && accepted.max_penetration > 0 &&
              accepted.max_penetration <= one_pass.gap_tolerance,
          "active moved body certifies in one pass without a multiplier-jump gate");

    body.clear_planes();
    const double huge = std::numeric_limits<double>::max();
    check(register_plane(body, {{huge, 0, 0}, axes[0]}), "register finite extreme plane point");
    body.positions()[0].x = -huge;
    check(advance(body, .05).status == Step::NumericalFailure, "overflowing plane difference preserves state");
}

Field contact_balance(const SoftBody& body, const State& before, double h, const SoftBodyStepOptions& opt,
                      double& tolerance) {
    const auto elastic = internal(body, body.positions());
    Field residual(body.node_count()), predictor = before.x;
    double reference = 0;
    for (std::size_t i = 0; i < body.node_count(); ++i) {
        if (body.is_pinned(i)) continue;
        const double m = body.masses()[i];
        const Vec3 applied = m * body.gravity() + before.force[i];
        predictor[i] = predictor[i] + h * before.v[i] + (h * h) * (body.gravity() + before.force[i] / m);
        reference = std::max(reference, norm(applied));
        residual[i] = (m / h) * (body.velocities()[i] - before.v[i]) - applied - elastic[i];
        check(near(body.velocities()[i], (body.positions()[i] - before.x[i]) / h, 0),
              "contact publishes the position-consistent velocity");
    }
    const auto initial = internal(body, predictor);
    for (std::size_t i = 0; i < body.node_count(); ++i)
        if (!body.is_pinned(i)) reference = std::max(reference, norm(initial[i]));
    tolerance = opt.absolute_force_tolerance + opt.relative_force_tolerance * reference;
    return residual;
}

void check_volume_gaps(const SoftBody& body, const SoftBodyStepOptions& opt, const SoftBodyStepResult& result) {
    double max_penetration = 0;
    for (const auto& plane : body.planes()) {
        for (Vec3 x : body.positions()) {
            const double d = gap(plane, x);
            max_penetration = std::max(max_penetration, -d);
            check(d >= -opt.gap_tolerance, "published vertex satisfies half-space");
        }
        for (const auto& t : body.tetrahedra()) {
            // Form the affine sample relative to its first vertex.
            const Vec3 a = body.positions()[t[0]];
            const Vec3 inside = a + .15 * (body.positions()[t[1]] - a) + .25 * (body.positions()[t[2]] - a) +
                                .35 * (body.positions()[t[3]] - a);
            check(gap(plane, inside) >= -opt.gap_tolerance, "tetrahedral interior satisfies half-space");
        }
    }
    check(result.max_penetration == max_penetration, "maximum penetration includes every vertex");
}

double audit_single_plane(const SoftBody& body, const State& before, double h, const SoftBodyStepOptions& opt,
                          const SoftBodyStepResult& result) {
    check(result.status == Step::Stepped, "single-plane solve certifies the public state");
    if (result.status != Step::Stepped) {
        std::cerr << "plane step status " << int(result.status) << " pass/Newton/CG "
                  << result.contact_passes << '/' << result.outer_iterations << '/' << result.cg_iterations
                  << " residual/gap " << result.force_residual << '/' << result.max_penetration << '\n';
        return 0;
    }
    check_volume_gaps(body, opt, result);
    double force_tolerance;
    const auto balance = contact_balance(body, before, h, opt, force_tolerance);
    const auto& plane = body.planes().front();
    const double roundoff = 64 * eps * body.material().youngs_modulus;
    const double threshold = std::sqrt(3.) * force_tolerance + roundoff;
    check(result.force_residual <= force_tolerance + roundoff, "physical tolerance excludes AL penalty");
    double total = 0;
    for (std::size_t i = 0; i < body.node_count(); ++i) {
        if (body.is_pinned(i)) continue;
        const double lambda = dot(plane.normal, balance[i]);
        const double d = gap(plane, body.positions()[i]);
        check(lambda >= -threshold, "reconstructed normal reaction is nonnegative to force tolerance");
        if (d > opt.gap_tolerance) check(std::abs(lambda) <= threshold, "separated vertex is unloaded");
        if (lambda > threshold) check(std::abs(d) <= opt.gap_tolerance, "positive reconstructed reaction is complementary");
        const Vec3 v = body.velocities()[i];
        const Vec3 slip = v - dot(v, plane.normal) * plane.normal;
        const Vec3 tangent = balance[i] - lambda * plane.normal;
        const Vec3 modeled = (-plane.friction * std::max(0., lambda)) *
            (slip / std::hypot(length(slip), opt.friction_smoothing_velocity));
        // For the axis-aligned floor, projecting out the normal does not
        // amplify the infinity-norm force tolerance.
        const double budget = plane.friction == 0 && plane.normal.y == 1 ? force_tolerance : (2 + plane.friction) * threshold;
        check(norm(tangent - modeled) <= budget + roundoff, "independent unlagged velocity-space tangential balance");
        total += lambda;
    }
    return total;
}



double total_mass(const SoftBody& body) {
    double mass = 0;
    for (double m : body.masses()) mass += m;
    return mass;
}

Vec3 center_velocity(const SoftBody& body) {
    Vec3 momentum{};
    for (std::size_t i = 0; i < body.node_count(); ++i)
        momentum = momentum + body.masses()[i] * body.velocities()[i];
    return momentum / total_mass(body);
}

void resting_and_squeezed_contact() {
    auto block = kuhn(1, 1, 1);
    for (auto& x : block.x) x = 2 * x;
    SoftBodyStepOptions opt;
    opt.max_contact_passes = 180;
    opt.max_outer_iterations = 90;
    opt.gap_tolerance = 2e-7;
    constexpr double g = 9.81;
    for (double young : {1e4, 1e7}) {
        for (double nu : {.3, .49}) {
            for (double h : {.005, .05, .2}) {
                auto body = make(block, {young, nu, 20});
                check(register_plane(body, {}), "register resting-block floor");
                body.set_gravity({0, -g, 0});
                const State before(body);
                const auto r = advance(body, h, opt);
                audit_single_plane(body, before, h, opt, r);
                check(r.contact_passes > 0 && r.cg_iterations > 0, "resting block exercises coupled solve");
                if (h != .2 || r.status != Step::Stepped) continue;

                // Damp the approach to rest between independent implicit
                // steps, then measure the remaining inertial term explicitly.
                double inertia = inf, reaction = 0;
                for (int it = 0; it < 30; ++it) {
                    std::fill(body.velocities().begin(), body.velocities().end(), Vec3{});
                    const State old(body);
                    const auto relaxed = advance(body, h, opt);
                    reaction = audit_single_plane(body, old, h, opt, relaxed);
                    if (relaxed.status != Step::Stepped) break;
                    inertia = 0;
                    for (std::size_t i = 0; i < body.node_count(); ++i)
                        inertia = std::max(inertia, (body.masses()[i] / h) * norm(body.velocities()[i]));
                    if (inertia < 2e-4) break;
                }
                const double weight = total_mass(body) * g;
                check(inertia < 2e-4 && std::abs(reaction - weight) < 2e-3, "unpinned static reactions balance total weight");
            }
        }
    }

    auto low = make(block, {1e7, .49, 20});
    low.set_gravity({0, -.5, 0});
    check(register_plane(low, {}), "register low-gravity high-stiffness floor");
    const State low_before(low);
    const auto low_result = advance(low, .05, opt);
    audit_single_plane(low, low_before, .05, opt, low_result);
    check(low_result.force_residual < 2e-7 && low_result.outer_iterations > 0, "low load retains a physical force tolerance");

    std::array<bool, 8> top{};
    for (std::size_t i = 0; i < top.size(); ++i) top[i] = block.x[i].y == 1;
    auto squeeze = make(block, {1e4, .3, 20}, top);
    check(register_plane(squeeze, {{0, .02, 0}}), "register squeezing plane");
    const State squeeze_before(squeeze);
    const auto squeezed = advance(squeeze, .05, opt);
    const double squeeze_reaction = audit_single_plane(squeeze, squeeze_before, .05, opt, squeezed);
    check(squeeze_reaction > 1, "top-supported squeeze has a nonzero reaction without requiring a free-body weight balance");

    auto inverted = make(unit_tet(), {20, .3, 10});
    inverted.positions()[3].z = -.5;
    check(det(edges(inverted.positions(), inverted.tetrahedra()[0])) < 0, "fixture starts inverted");
    check(register_plane(inverted, {}), "register inverted-element floor");
    inverted.set_gravity({0, -g, 0});
    const State inverted_before(inverted);
    const auto folded = advance(inverted, .02, opt);
    audit_single_plane(inverted, inverted_before, .02, opt, folded);
    check(det(edges(inverted.positions(), inverted.tetrahedra()[0])) < 0 && folded.contact_passes > 0,
          "certificate covers the volume of an inverted tetrahedron");
}

void angled_and_multiple_planes() {
    const auto cube = kuhn(1, 1, 1);
    const Quat rotation = *from_axis_angle(axes[2], .31);
    auto tilted = cube;
    for (auto& x : tilted.x) x = rotate(rotation, x);
    const Vec3 normal = rotate(rotation, axes[1]);
    SoftBodyStepOptions opt;
    opt.max_contact_passes = 150;
    auto incline = make(tilted, {2000, .3, 20});
    check(register_plane(incline, {{}, normal}), "register inclined plane");
    incline.set_gravity({0, -9.81, 0});
    const State incline_old(incline);
    const auto incline_step = advance(incline, .025, opt);
    audit_single_plane(incline, incline_old, .025, opt, incline_step);

    for (int fixture : {0, 1, 2}) {
        auto body = make(cube, {2000, .3, 20});
        check(register_plane(body, {}), "register shared floor");
        const Vec3 other = fixture == 0 ? axes[0] : fixture == 1 ? axes[1] :
            rotate(*from_axis_angle(axes[2], -2e-4), axes[1]);
        check(register_plane(body, {{}, other}), "register corner or redundant plane");
        body.set_gravity(fixture == 0 ? Vec3{-5, -9.81, 0} : Vec3{0, -9.81, 0});
        const State old(body);
        const auto r = advance(body, .03, opt);
        check(r.status == Step::Stepped, "multiple-plane solve");
        if (r.status != Step::Stepped) {
            std::cerr << "multi-plane fixture " << fixture << " status " << int(r.status)
                      << " residual/gap " << r.force_residual << '/' << r.max_penetration << '\n';
            continue;
        }
        check_volume_gaps(body, opt, r);
        double tolerance;
        const auto residual = contact_balance(body, old, .03, opt, tolerance);
        check(r.force_residual <= tolerance + 1e-11, "multi-plane published physical residual");
        const double error = std::sqrt(3.) * tolerance + 1e-11;
        for (std::size_t i = 0; i < body.node_count(); ++i) {
            const Vec3 b = residual[i], x = body.positions()[i];
            check(std::abs(b.z) <= error, "force lies in the plane-normal span");
            const bool floor_active = gap(body.planes()[0], x) <= opt.gap_tolerance;
            const bool other_active = gap(body.planes()[1], x) <= opt.gap_tolerance;
            if (!floor_active && !other_active) {
                check(norm(b) <= error, "vertex clear of both planes has no reaction");
            } else if (fixture == 0) {
                check(b.x >= -error && b.y >= -error && (other_active || std::abs(b.x) <= error) &&
                          (floor_active || std::abs(b.y) <= error), "corner reaction satisfies both independent signs and gaps");
            } else {
                check(b.y >= -error && b.x >= -error && b.x <= b.y * (other.x / other.y) + 2 * error,
                      "redundant reaction belongs to nonnegative normal cone without selecting a split");
            }
        }
    }

    constexpr Vec3 shift{1e6, -2e6, 3e6};
    auto far = make(cube, {2000, .3, 20});
    for (auto& x : far.positions()) x = x + shift;
    far.set_gravity({0, -9.81, 0});
    check(register_plane(far, {shift}), "register far-origin floor");
    opt.absolute_force_tolerance = 3e-5;
    const State old(far);
    const auto moved = advance(far, .03, opt);
    audit_single_plane(far, old, .03, opt, moved);

    const auto tiny = unit_tet();
    const std::array pins{false, true, true, true};
    auto translated = tiny;
    for (auto& x : translated.x) x = x + shift;
    auto exact_gap = make(translated, {100, .3, 20}, pins);
    const Vec3 n = Vec3{1, 3, 2} / std::sqrt(14.);
    exact_gap.set_gravity(-9.81 * n);
    // Choose the plane intercept with an oblique offset on the world grid.
    const Vec3 point = shift + Vec3{.000013, 0, 0};
    check(register_plane(exact_gap, {point, n}), "register oblique far-origin plane");
    opt.gap_tolerance = 0;
    opt.max_contact_passes = 8;
    opt.absolute_force_tolerance = .001;
    const auto exhausted = advance(exact_gap, .025, opt);
    check(exhausted.status == Step::NoConvergence && exhausted.contact_passes == opt.max_contact_passes,
          "far-origin unrepresentable contact is not certified with zero gap allowance");
    opt.gap_tolerance = 1e-8;
    opt.max_contact_passes = 32;
    const State retry_before(exact_gap);
    const auto retry = advance(exact_gap, .025, opt);
    audit_single_plane(exact_gap, retry_before, .025, opt, retry);
}

void planar_friction() {
    auto slab = kuhn(4, 1, 2);
    for (auto& x : slab.x) x.y *= .32;
    constexpr double mu = .5, g = 9.81, eta = .5, h = .05;
    const SoftBodyMaterial law{2e4, .3, 100};
    SoftBodyStepOptions opt;
    opt.absolute_force_tolerance = 5e-6;
    opt.max_contact_passes = 160;
    double previous = 0;
    for (double smoothing : {.01, .005}) {
        auto body = make(slab, law);
        check(register_plane(body, {{}, axes[1], mu}), "register slab friction");
        opt.friction_smoothing_velocity = smoothing;
        body.set_gravity({0, -g, 0});
        for (int frame = 0; frame < 36; ++frame) {
            for (std::size_t i = 0; i < body.node_count(); ++i)
                body.forces()[i].x = body.masses()[i] * eta * mu * g;
            const State old(body);
            const auto r = advance(body, h, opt);
            audit_single_plane(body, old, h, opt, r);
            if (r.status != Step::Stepped) break;
        }
        const double actual = center_velocity(body).x;
        const double expected = smoothing * eta / std::sqrt(1 - eta * eta);
        check(std::abs(actual - expected) < .12 * expected, "steady deformable creep approaches the slider oracle");
        if (previous > 0) check(std::abs(actual / previous - .5) < .08, "halved regularization approximately halves creep");
        previous = actual;
        std::cout << "slab creep " << actual << " m/s (oracle " << expected << " m/s)\n";
    }

    auto sliding = make(slab, law);
    check(register_plane(sliding, {{}, axes[1], mu}), "register sliding slab plane");
    sliding.set_gravity({0, -g, 0});
    for (auto& v : sliding.velocities()) v.x = .85;
    double speed = .85;
    for (int frame = 0; frame < 3; ++frame) {
        const State before(sliding);
        const auto r = advance(sliding, h, opt);
        audit_single_plane(sliding, before, h, opt, r);
        const double next = center_velocity(sliding).x;
        check(speed > next && std::abs((speed - next) / h - mu * g) < .8, "fast horizontal slip decelerates at Coulomb scale");
        speed = next;
    }

    const auto q = *from_axis_angle(axes[2], -.22);
    for (auto& x : slab.x) x = rotate(q, x);
    const Vec3 n = rotate(q, axes[1]), downhill = rotate(q, axes[0]);
    auto inclined = make(slab, law);
    check(register_plane(inclined, {{}, n, mu}), "register oblique friction plane");
    inclined.set_gravity({0, -g, 0});
    for (int frame = 0; frame < 24; ++frame) {
        const State old(inclined);
        const auto r = advance(inclined, h, opt);
        audit_single_plane(inclined, old, h, opt, r);
        if (r.status != Step::Stepped) break;
    }
    const double eta_incline = std::tan(.22) / mu;
    const double creep = opt.friction_smoothing_velocity * eta_incline / std::sqrt(1 - eta_incline * eta_incline);
    check(std::abs(dot(center_velocity(inclined), downhill) - creep) < .20 * creep,
          "inclined three-dimensional slab exhibits sub-threshold creep");
}


} // namespace

int main() {
    try {
        creation();
        equilibrium_and_motion();
        affine_patch();
        small_strain();
        cantilever_and_inversion();
        atomic_failures();
        plane_management_and_failures();
        resting_and_squeezed_contact();
        angled_and_multiple_planes();
        planar_friction();
    } catch (const std::exception& error) {
        check(false, error.what());
    }
    std::cout << checks - failures << '/' << checks << " checks passed, " << calls << " step calls, "
              << step_allocations << " step allocations, " << creation_allocations << " fixture creation allocations\n";
    std::cout << plane_allocations << " plane registration allocations\n";
    return failures != 0;
}
