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
#include <exception>
#include <initializer_list>
#include <iostream>
#include <iomanip>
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
using Status = SoftBodyStepStatus;
using Field = std::vector<Vec3>;

constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double gravity = 9.81;
constexpr std::size_t fixture_plane_limit = 5; // The open box is the largest plane set.
constexpr std::array<Vec3, 3> axis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
constexpr Vec3 up = axis[1];
constexpr SoftBodyPlane floor_plane{};
std::size_t checks = 0, failures = 0, calls = 0, rollbacks = 0, step_allocations = 0, setup_allocations = 0;

bool check(bool yes, std::string_view label, std::string_view context = {}, int frame = 0) {
    ++checks;
    if (!yes && ++failures <= 35) std::cerr << "FAIL " << label << " [" << context << ", frame " << frame << "]\n";
    return yes;
}

double norm(Vec3 v) { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }
bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
double gap(const SoftBodyPlane& p, Vec3 x) { return dot(x - p.point, p.normal); }

Mat3 cols(Vec3 a, Vec3 b, Vec3 c) { return Mat3{{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}}; }
Vec3 col(const Mat3& m, std::size_t j) { return {m(0, j), m(1, j), m(2, j)}; }
Mat3 cof(const Mat3& f) {
    return cols(cross(col(f, 1), col(f, 2)), cross(col(f, 2), col(f, 0)), cross(col(f, 0), col(f, 1)));
}
Mat3 edges(std::span<const Vec3> x, const TetrahedronIndices& t) {
    return cols(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]);
}

struct Mesh { Field vertices; std::vector<TetrahedronIndices> tets; };

Mesh brick(std::size_t nx, std::size_t ny, std::size_t nz, Vec3 size) {
    Mesh mesh;
    const auto id = [=](std::size_t x, std::size_t y, std::size_t z) { return (x * (ny + 1) + y) * (nz + 1) + z; };
    for (std::size_t i = 0; i <= nx; ++i)
        for (std::size_t j = 0; j <= ny; ++j)
            for (std::size_t k = 0; k <= nz; ++k)
                mesh.vertices.push_back({size.x * double(i) / double(nx), size.y * double(j) / double(ny),
                                         size.z * double(k) / double(nz)});
    for (std::size_t i = 0; i < nx; ++i) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t k = 0; k < nz; ++k) {
                std::array<std::size_t, 3> order{0, 1, 2};
                do {
                    std::array xyz{i, j, k};
                    TetrahedronIndices tet{};
                    tet[0] = id(i, j, k);
                    for (std::size_t a = 0; a < 3; ++a) {
                        ++xyz[order[a]];
                        tet[a + 1] = id(xyz[0], xyz[1], xyz[2]);
                    }
                    if (dot(cross(axis[order[0]], axis[order[1]]), axis[order[2]]) < 0) std::swap(tet[1], tet[2]);
                    mesh.tets.push_back(tet);
                } while (std::next_permutation(order.begin(), order.end()));
            }
        }
    }
    return mesh;
}

SoftBody make(const Mesh& m, SoftBodyMaterial law, std::span<const bool> pins = {}) {
    const auto before = allocations;
    auto created = create_soft_body(m.vertices, m.tets, law, pins);
    setup_allocations += allocations - before;
    if (created.status != SoftBodyCreateStatus::Created) throw std::runtime_error("valid stability fixture failed creation");
    return std::move(created.body.value());
}

void add(SoftBody& body, SoftBodyPlane p, Vec3 offset = {}) {
    const auto before = allocations;
    p.point = p.point + offset;
    if (!body.add_plane(p)) throw std::runtime_error("valid stability plane failed registration");
    setup_allocations += allocations - before;
}

void initialize(SoftBody& body, Vec3 shift, Vec3 velocity, Vec3 g) {
    body.set_gravity(g);
    for (std::size_t i = 0; i < body.node_count(); ++i) {
        body.positions()[i] = body.rest_positions()[i] + shift;
        body.velocities()[i] = velocity;
    }
}

struct Element {
    Mat3 inverse;
    std::array<Vec3, 4> gradient;
    double volume;
};

struct Law {
    double mu_bar, lambda_bar, alpha;
};

Law textbook(SoftBodyMaterial material) {
    const double nu = material.poisson_ratio;
    const double mu = material.youngs_modulus / (2 * (1 + nu));
    const double lambda = material.youngs_modulus * nu / ((1 + nu) * (1 - 2 * nu));
    const double m = 4 * mu / 3, l = lambda + 5 * mu / 6;
    return {m, l, 1 + .75 * m / l};
}

struct Constitutive { Mat3 stress; double energy, j; };

// Direct differentiation of Eq. 14 using the rounded deformation gradient.
// The reference energy is subtracted analytically. This oracle does not
// reuse the solver's displacement-gradient stress or incremental potential.
template<bool measure_energy = true>
Constitutive evaluate(const Mat3& f, Law law) {
    const Mat3 c = cof(f);
    const double j = dot(col(f, 0), col(c, 0));
    double ic = 0;
    for (std::size_t i = 0; i < 3; ++i) ic += dot(col(f, i), col(f, i));
    const double a = law.mu_bar * (1 - 1 / (1 + ic)), b = law.lambda_bar * (j - law.alpha);
    const Mat3 p = cols(a * col(f, 0) + b * col(c, 0), a * col(f, 1) + b * col(c, 1), a * col(f, 2) + b * col(c, 2));
    if constexpr (!measure_energy) return {p, 0, j};
    const double dj = j - 1, di = ic - 3;
    const double energy = .5 * (law.mu_bar * (di - std::log1p(di / 4)) +
                               law.lambda_bar * dj * (dj + 2 * (1 - law.alpha)));
    return {p, energy, j};
}

bool bytes_equal(std::span<const Vec3> actual, std::span<const Vec3> expected) {
    return std::memcmp(actual.data(), expected.data(), actual.size_bytes()) == 0;
}

bool in_normal_cone(Vec3 force, std::span<const Vec3> normals, double tolerance) {
    if (norm(force) <= tolerance) return true;
    const auto matches = [&](Vec3 candidate) { return finite(candidate) && norm(candidate - force) <= tolerance; };
    // In three dimensions a cone witness needs at most three generators.
    for (std::size_t i = 0; i < normals.size(); ++i) {
        const Vec3 a = normals[i];
        if (matches(std::max(0., dot(force, a)) * a)) return true;
        for (std::size_t j = 0; j < i; ++j) {
            const Vec3 b = normals[j], ab = cross(a, b);
            const double denominator = dot(ab, ab);
            if (!(denominator > 64 * eps * eps)) continue;
            const double wa = dot(cross(force, b), ab) / denominator;
            const double wb = dot(cross(a, force), ab) / denominator;
            if (matches(std::max(0., wa) * a + std::max(0., wb) * b)) return true;
            for (std::size_t k = 0; k < j; ++k) {
                const Vec3 c = normals[k];
                const double det = dot(c, ab);
                if (std::abs(det) <= 64 * eps) continue;
                const double x = dot(force, cross(b, c)) / det;
                const double y = dot(force, cross(c, a)) / det;
                const double z = dot(force, ab) / det;
                if (matches(std::max(0., x) * a + std::max(0., y) * b + std::max(0., z) * c)) return true;
            }
        }
    }
    return false;
}

struct Frame {
    SoftBodyStepResult result;
    Vec3 center{}, velocity{}, reaction{};
    double kinetic = 0, elastic = 0, potential = 0, min_j = 1;
    double residual = 0, inertia = 0;
    std::array<int, fixture_plane_limit> active{};
    double energy() const { return kinetic + elastic + potential; }
};

// These buffers are allocated once per fixture. Each call reconstructs
// forces and the physical load scale from the public states and rest mesh.
struct Audit {
    Field x, v, forces, predictor, internal, prediction_forces;
    std::vector<Element> element;
    Law law;
    double mass = 0, elastic_scale = 0;

    explicit Audit(const SoftBody& body)
        : x(body.node_count()), v(x.size()), forces(x.size()), predictor(x.size()), internal(x.size()),
          prediction_forces(x.size()), law(textbook(body.material())) {
        for (double m : body.masses()) mass += m;
        for (const auto& t : body.tetrahedra()) {
            const auto d = edges(body.rest_positions(), t);
            const auto c = cof(d);
            const double det = dot(col(d, 0), col(c, 0));
            const Vec3 b = col(c, 0) / det, e = col(c, 1) / det, f = col(c, 2) / det;
            element.push_back({transpose(cols(b, e, f)), {-(b + e + f), b, e, f}, det / 6});
            for (auto g : element.back().gradient)
                elastic_scale += std::max(law.mu_bar, law.lambda_bar) * (det / 6) * length(g);
        }
    }

    Frame step(SoftBody& body, double h, const SoftBodyStepOptions& opt, std::string_view label, int frame) {
        std::copy(body.positions().begin(), body.positions().end(), x.begin());
        std::copy(body.velocities().begin(), body.velocities().end(), v.begin());
        std::copy(body.forces().begin(), body.forces().end(), forces.begin());
        const auto before = allocations;
        Frame out{body.step(h, opt)};
        const auto used = allocations - before;
        ++calls;
        step_allocations += used;
        check(used == 0, "step allocates nothing", label, frame);
        if (out.result.status != Status::Stepped) {
            ++rollbacks;
            check(bytes_equal(body.positions(), x) && bytes_equal(body.velocities(), v) && bytes_equal(body.forces(), forces),
                  "failed frame preserves state and pending forces byte for byte", label, frame);
            return out;
        }
        audit(body, h, opt, out, label, frame);
        return out;
    }

    void audit(const SoftBody& body, double h, const SoftBodyStepOptions& opt, Frame& out, std::string_view label, int frame) {
        const auto passed = [&](bool yes, std::string_view what) { check(yes, what, label, frame); };
        const auto positions = body.positions(), velocity = body.velocities();
        const auto planes = body.planes();
        const Vec3 g = body.gravity();
        double force_ref = 0, max_penetration = 0;
        Vec3 old_momentum{}, external{};
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double mass_i = body.masses()[i];
            out.center = out.center + mass_i * positions[i];
            out.velocity = out.velocity + mass_i * velocity[i];
            old_momentum = old_momentum + mass_i * v[i];
            external = external + forces[i];
            out.kinetic += .5 * mass_i * dot(velocity[i], velocity[i]);
            predictor[i] = {};
            if (!body.is_pinned(i)) {
                predictor[i] = h * v[i] + (h * h) * (g + forces[i] / mass_i);
                force_ref = std::max(force_ref, norm(mass_i * g + forces[i]));
                passed(finite(velocity[i]) && norm(velocity[i] - (positions[i] - x[i]) / h) == 0,
                       "free velocity is position-consistent");
            } else {
                passed(std::memcmp(&positions[i], &x[i], sizeof(Vec3)) == 0 &&
                       std::memcmp(&velocity[i], &v[i], sizeof(Vec3)) == 0, "pinned bytes unchanged");
            }
            passed(norm(body.forces()[i]) == 0, "published step consumes forces");
        }
        out.potential = -dot(g, out.center);
        out.center = out.center / mass;
        const Vec3 com_reaction = (out.velocity - old_momentum) / h - mass * g - external;
        out.velocity = out.velocity / mass;
        std::fill(internal.begin(), internal.end(), Vec3{});
        std::fill(prediction_forces.begin(), prediction_forces.end(), Vec3{});
        double min_j = std::numeric_limits<double>::infinity();
        for (std::size_t e = 0; e < element.size(); ++e) {
            const auto& t = body.tetrahedra()[e];
            const auto& elem = element[e];
            const auto current = evaluate(edges(positions, t) * elem.inverse, law);
            const auto old = edges(x, t), d = edges(predictor, t);
            const auto predicted = evaluate<false>(cols(col(old, 0) + col(d, 0), col(old, 1) + col(d, 1),
                                                        col(old, 2) + col(d, 2)) * elem.inverse, law);
            out.elastic += elem.volume * current.energy;
            min_j = std::min(min_j, current.j);
            for (std::size_t a = 0; a < 4; ++a) {
                internal[t[a]] = internal[t[a]] - elem.volume * (current.stress * elem.gradient[a]);
                prediction_forces[t[a]] = prediction_forces[t[a]] - elem.volume * (predicted.stress * elem.gradient[a]);
            }
            for (const auto& p : planes) {
                const Vec3 a = positions[t[0]];
                // Evaluate the exact affine barycentric combination of the
                // published vertices relative to a, without re-rounding a
                // world-coordinate point that is not itself a stored node.
                const Vec3 offset = .2 * (positions[t[1]] - a) + .25 * (positions[t[2]] - a) +
                                    .3 * (positions[t[3]] - a);
                const double d_inside = gap(p, a) + dot(offset, p.normal);
                passed(d_inside >= -opt.gap_tolerance - 16 * eps * length(offset), "interior barycentric gap feasible");
            }
        }
        out.min_j = min_j;
        for (std::size_t i = 0; i < x.size(); ++i)
            if (!body.is_pinned(i)) force_ref = std::max(force_ref, norm(prediction_forces[i]));
        const double tolerance = opt.absolute_force_tolerance + opt.relative_force_tolerance * force_ref;
        const double rounding = 128 * eps * (1 + force_ref + elastic_scale);
        passed(std::isfinite(out.energy()) && std::isfinite(min_j), "textbook energy and determinants are finite");
        passed(out.result.force_residual <= tolerance + rounding, "reported residual meets independently computed physical tolerance");

        const bool frictionless = std::all_of(planes.begin(), planes.end(), [](const auto& p) { return p.friction == 0; });
        double momentum_scale = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            std::array<Vec3, fixture_plane_limit> active{};
            std::size_t count = 0;
            for (std::size_t p = 0; p < planes.size(); ++p) {
                const double d = gap(planes[p], positions[i]);
                passed(std::isfinite(d) && d >= -opt.gap_tolerance, "published vertex gap feasible");
                max_penetration = std::max(max_penetration, -d);
                if (d <= opt.gap_tolerance) {
                    ++out.active[p];
                    active[count++] = planes[p].normal;
                }
            }
            if (body.is_pinned(i)) continue;
            const double m = body.masses()[i];
            const Vec3 inertia = (m / h) * (velocity[i] - v[i]);
            const Vec3 b = inertia - m * g - forces[i] - internal[i];
            passed(finite(b), "independent nodal balance finite");
            momentum_scale += m * (norm(v[i]) + norm(velocity[i])) / h + norm(m * g) + norm(forces[i]);
            out.inertia = std::max(out.inertia, norm(inertia));
            out.reaction = out.reaction + b;
            if (count == 0) {
                out.residual = std::max(out.residual, norm(b));
                passed(norm(b) <= tolerance + rounding, "unloaded vertex satisfies independent force balance");
            }
            if (planes.size() == 1) {
                const auto& plane = planes.front();
                const Vec3 n = plane.normal;
                const double lambda = dot(n, b);
                const double normal_error = std::sqrt(3.) * (tolerance + rounding);
                passed(lambda >= -normal_error && (lambda <= normal_error || count != 0),
                       "single-plane Signorini reconstruction");
                const Vec3 slip = velocity[i] - dot(n, velocity[i]) * n;
                const Vec3 force = std::max(0., lambda) * n -
                    (plane.friction * std::max(0., lambda)) * (slip / std::hypot(length(slip), opt.friction_smoothing_velocity));
                const double defect = norm(b - force);
                out.residual = std::max(out.residual, defect);
                const double allowance = n.y == 1 && plane.friction == 0 ? tolerance + rounding :
                    (1 + std::sqrt(3.) * (1 + plane.friction)) * (tolerance + rounding);
                passed(defect <= allowance, "unlagged velocity-space Coulomb force balance");
            }
            if (planes.size() > 1 && frictionless)
                passed(in_normal_cone(b, std::span(active).first(count), 3 * (tolerance + rounding)),
                       "frictionless reaction lies in the active normal cone");
        }
        if (planes.size() > 1) {
            // All multi-plane fixtures are free. Stationary pins would add
            // unknown support reactions to this COM identity.
            passed(norm(out.reaction - com_reaction) <= rounding + 128 * eps * momentum_scale,
                   "multi-plane vector reaction equals COM momentum balance");
        }
        passed(max_penetration == out.result.max_penetration, "max penetration agrees including pinned vertices");
    }
};

bool stepped(const Frame& f, std::string_view label, int frame) {
    if (check(f.result.status == Status::Stepped, "trajectory step converges", label, frame)) return true;
    std::cerr << label << " status=" << int(f.result.status) << " at " << frame
              << ", passes/Newton/CG/backtracks=" << f.result.contact_passes << '/' << f.result.outer_iterations << '/'
              << f.result.cg_iterations << '/' << f.result.line_search_backtracks << ", force/gap="
              << f.result.force_residual << '/' << f.result.max_penetration << '\n';
    return false;
}


struct Track {
    double peak_kinetic = 0, peak_elastic = 0, peak_energy = 0, min_j = 1;
    int peak_passes = 0, peak_newton = 0, peak_cg = 0;
    std::array<int, fixture_plane_limit> first{}, releases{};

    void sample(const Frame& f, const Frame& old, int index) {
        peak_kinetic = std::max(peak_kinetic, f.kinetic);
        peak_elastic = std::max(peak_elastic, f.elastic);
        peak_energy = std::max(peak_energy, std::abs(f.energy()));
        min_j = std::min(min_j, f.min_j);
        peak_passes = std::max(peak_passes, f.result.contact_passes);
        peak_newton = std::max(peak_newton, f.result.outer_iterations);
        peak_cg = std::max(peak_cg, f.result.cg_iterations);
        for (std::size_t p = 0; p < first.size(); ++p) {
            if (first[p] == 0 && f.active[p] != 0) first[p] = index;
            if (f.active[p] < old.active[p]) ++releases[p];
        }
    }
};

SoftBodyStepOptions trajectory_options() {
    SoftBodyStepOptions opt;
    opt.max_contact_passes = 96;
    return opt;
}

void free_fall_and_ringdown() {
    const auto block = brick(1, 1, 1, {.4, .4, .4});
    const Vec3 g = -gravity * up, v0{.25, -.11, -.37};
    constexpr SoftBodyMaterial law{420, .3, 10};
    auto falling = make(block, law);
    add(falling, floor_plane);
    initialize(falling, {0, .65, .1}, v0, g);
    const Vec3 x0{.2, .85, .3};
    constexpr double h = .014;
    Audit preimpact(falling);
    const double e0 = .5 * preimpact.mass * dot(v0, v0) - preimpact.mass * dot(g, x0);
    double max_error = 0;
    for (int n = 1; n <= 21; ++n) {
        const auto f = preimpact.step(falling, h, {}, "free fall", n);
        if (!stepped(f, "free fall", n)) break;
        check(f.result.contact_passes == 0 && f.result.outer_iterations == 0 &&
                  std::all_of(falling.positions().begin(), falling.positions().end(),
                      [](Vec3 x) { return x.y > 0; }), "pre-impact frame is strictly separated");
        const Vec3 v_expected = v0 + (n * h) * g;
        const Vec3 x_expected = x0 + (n * h) * v0 + (.5 * n * (n + 1) * h * h) * g;
        const double energy_drop = -.5 * n * preimpact.mass * h * h * dot(g, g);
        check(norm(f.velocity - v_expected) <= 2e-12 && norm(f.center - x_expected) <= 2e-13,
              "exact discrete Backward Euler center trajectory");
        const double error = std::abs((f.energy() - e0) - energy_drop);
        max_error = std::max(max_error, error);
        check(error <= 3e-11, "exact discrete Backward Euler free fall energy loss");
    }

    auto body = make(block, law);
    add(body, floor_plane);
    initialize(body, {0, .15, 0}, {}, g);
    Audit audit(body);
    Track track;
    Frame last{};
    int turns = 0;
    double previous = 0;
    const auto opt = trajectory_options();
    for (int n = 1; n <= 560; ++n) {
        const auto f = audit.step(body, h, opt, "ring-down", n);
        if (!stepped(f, "ring-down", n)) break;
        track.sample(f, last, n);
        check(f.min_j > 0, "drop maintains positive element Jacobians");
        if (track.first[0] != 0) {
            double relative_y = 0;
            for (std::size_t i = 0; i < body.node_count(); ++i)
                relative_y += (body.rest_positions()[i].y > 0 ? 1 : -1) * body.velocities()[i].y;
            if (std::abs(relative_y) > 1e-5) {
                if (relative_y * previous < 0) ++turns;
                previous = relative_y;
            }
        }
        last = f;
    }
    const double weight = audit.mass * gravity;
    check(track.first[0] > 0 && turns >= 4, "impact excites repeated elastic wave reversals");
    check(track.peak_energy <= 2 * weight * .35, "drop energy remains bounded through contact activation");
    check(last.kinetic < track.peak_kinetic * 1e-8 && last.inertia < 2e-5 &&
              norm(last.reaction - weight * up) < 2e-4, "natural ring-down reaches static weight balance");
    std::cout << "Free-fall max energy error=" << max_error << " J; drop impact=" << track.first[0]
              << " wave reversals=" << turns << " min J=" << track.min_j
              << " Tpeak/Tfinal/Upeak/Vfinal (J)=" << track.peak_kinetic << '/' << last.kinetic << '/'
              << track.peak_elastic << '/' << last.potential
              << " final active nodes/reaction (N)=" << last.active[0] << '/' << last.reaction.y
              << "; peak passes/Newton/CG="
              << track.peak_passes << '/' << track.peak_newton << '/' << track.peak_cg << '\n';

    auto impact = make(block, law);
    add(impact, floor_plane);
    initialize(impact, {0, .005, 0}, {0, -1.5, 0}, g);
    impact.forces()[0] = {.05, -.03, .02};
    Audit stress(impact);
    const std::array limits{&SoftBodyStepOptions::max_contact_passes, &SoftBodyStepOptions::max_outer_iterations,
                            &SoftBodyStepOptions::max_cg_iterations, &SoftBodyStepOptions::max_line_search_trials};
    for (std::size_t i = 0; i < limits.size(); ++i) {
        auto restricted = opt;
        restricted.*limits[i] = i == 3 ? 0 : 1;
        const auto f = stress.step(impact, h, restricted, "impact budget", int(i));
        const auto& r = f.result;
        const std::array exhausted{r.max_penetration > restricted.gap_tolerance,
                                   r.outer_iterations == 1, r.cg_iterations > 0 && r.cg_iterations <= r.outer_iterations,
                                   r.cg_iterations > 0 && r.line_search_backtracks == 0};
        if (!check(r.status == Status::NoConvergence && r.contact_passes == 1 && exhausted[i],
                   "each tight budget fails atomically during impact", "impact budget", int(i))) {
            std::cerr << "status/pass/Newton/CG/backtracks=" << int(r.status) << '/' << r.contact_passes << '/'
                      << r.outer_iterations << '/' << r.cg_iterations << '/' << r.line_search_backtracks
                      << " force/gap=" << r.force_residual << '/' << r.max_penetration << '\n';
        }
    }
    for (int n = 1; n <= 24; ++n) {
        const auto f = stress.step(impact, h, opt, "restored impact budgets", n);
        if (!stepped(f, "restored impact budgets", n)) break;
    }

    std::array<bool, 8> pins{};
    for (std::size_t i = 0; i < pins.size(); ++i) pins[i] = block.vertices[i].y == 0;
    auto violent = make(block, law, pins);
    add(violent, floor_plane);
    for (std::size_t i = 0; i < violent.node_count(); ++i) {
        if (violent.is_pinned(i)) continue;
        violent.positions()[i].y *= .08;
        violent.velocities()[i].y = -35;
        violent.forces()[i] = {1, -3, 2};
    }
    Audit compressed(violent);
    const auto extreme = compressed.step(violent, h, opt, "extreme compression", 1);
    check(extreme.result.status == Status::Stepped || extreme.result.status == Status::NoConvergence ||
              extreme.result.status == Status::NumericalFailure, "extreme impact publishes a certificate or rolls back");
    if (extreme.result.status != Status::Stepped) {
        const auto retry = compressed.step(violent, h / 32, opt, "small-step compression retry", 2);
        stepped(retry, "small-step compression retry", 2);
    }
    std::cout << "Compressed impact status=" << int(extreme.result.status) << '\n';
}

std::array<SoftBodyPlane, 3> corner_planes(double friction) {
    return {{{{}, axis[0], friction}, {{}, axis[1], friction}, {{}, axis[2], friction}}};
}

void container_run(const Mesh& mesh, std::span<const SoftBodyPlane> planes, Vec3 shift, Vec3 velocity, Vec3 g,
                   std::string_view label, int steps, double h) {
    auto body = make(mesh, {650, .3, 10});
    for (const auto& plane : planes) add(body, plane);
    initialize(body, shift, velocity, g);
    Audit audit(body);
    Track track;
    Frame last{};
    bool rebound_x = false, rebound_z = false;
    auto opt = trajectory_options();
    for (int n = 1; n <= steps; ++n) {
        const auto f = audit.step(body, h, opt, label, n);
        if (!stepped(f, label, n)) return;
        track.sample(f, last, n);
        if (planes.size() == 5) {
            rebound_x |= track.first[1] > 0 && f.velocity.x < -.01;
            rebound_z |= track.first[2] > 0 && f.velocity.z > .01;
        }
        last = f;
    }
    const double force_scale = audit.mass * length(g);
    check(last.kinetic < track.peak_kinetic * .002 && last.inertia < .03 * force_scale &&
              norm(last.reaction + audit.mass * g) < .035 * force_scale,
          "container approaches rest with vector weight balance", label);
    const bool corner = planes.size() == 3;
    if (corner) {
        check(track.first[1] > 0 && track.first[0] > track.first[1] && track.first[2] > track.first[0],
              "floor and separate walls activate sequentially", label);
        check(std::accumulate(track.releases.begin(), track.releases.end(), 0) > 0,
              "corner contacts deactivate during the trajectory", label);
    } else if (planes.size() == 5) {
        check(track.first[1] > 0 && track.first[2] > 0 && track.first[4] > track.first[2] &&
                  track.releases[1] > 0 && track.releases[2] > 0 && rebound_x && rebound_z,
              "two side walls engage and release, with first contact preceding the floor", label);
    } else {
        check(track.first[0] > 0 && track.first[1] > 0, "both support planes become active", label);
    }
    std::cout << label << " contact onsets";
    for (std::size_t p = 0; p < planes.size(); ++p) std::cout << ' ' << track.first[p];
    std::cout << " final T=" << last.kinetic << " J; weight defect="
              << norm(last.reaction + audit.mass * g) << " N; peak passes=" << track.peak_passes << '\n';
    if (label == "V-trough") {
        const double scalar_sum = last.reaction.y / planes[0].normal.y;
        check(std::abs(last.reaction.y - force_scale) < .035 * force_scale &&
                  scalar_sum > 1.1 * force_scale, "V-trough scalar loads exceed weight while vertical vector balances");
        std::cout << "Trough total scalar normal load/weight=" << scalar_sum / force_scale << '\n';
    }
}

void containers() {
    const auto cube = brick(1, 1, 1, {.4, .4, .4});
    for (double mu : {0., .15}) {
        const auto planes = corner_planes(mu);
        container_run(cube, planes, {.19, .12, .36}, {}, {-3, -gravity, -2},
                      mu == 0 ? "frictionless corner" : "frictional corner", 240, .018);
    }
    const Vec3 n1{.5, std::sqrt(.75), 0}, n2{-.5, std::sqrt(.75), 0};
    const std::array trough{SoftBodyPlane{{}, n1}, SoftBodyPlane{{}, n2}};
    container_run(cube, trough, {-.2, .27, 0}, {}, -gravity * up, "V-trough", 235, .018);

    const std::array room{SoftBodyPlane{{}, axis[0]}, SoftBodyPlane{{1.35, 0, 0}, -axis[0]},
                          SoftBodyPlane{{}, axis[2]}, SoftBodyPlane{{0, 0, 1.15}, -axis[2]},
                          SoftBodyPlane{{}, up, .35}};
    container_run(cube, room, {.58, .25, .115}, {2.1, 0, -1.4}, -gravity * up, "open box", 250, .018);

    const std::array duplicate{floor_plane, floor_plane};
    container_run(cube, duplicate, {-.2, .13, 0}, {}, -gravity * up, "coincident floors", 220, .018);
}


double slider(double old, double h, double mu, double smoothing) {
    double lo = 0, hi = old;
    for (int iter = 0; iter < 64; ++iter) {
        const double v = std::midpoint(lo, hi);
        const double residual = v - old + h * mu * gravity * v / std::hypot(v, smoothing);
        if (residual < 0) lo = v;
        else hi = v;
    }
    return std::midpoint(lo, hi);
}

void tangential_trajectories() {
    constexpr double h = .034, mu = .45, smoothing = .01;
    double scalar = 1.1;
    double tail_ratio = 0, initial_decel = 0;
    for (int i = 0; i < 36; ++i) {
        const double next = slider(scalar, h, mu, smoothing);
        check(next > 0 && next < scalar, "controlled unforced slider strictly decays");
        if (i == 0) initial_decel = (scalar - next) / h;
        if (next < 1e-4 * smoothing) tail_ratio = next / scalar;
        scalar = next;
    }
    const double predicted_ratio = 1 / (1 + h * mu * gravity / smoothing);
    check(std::abs(initial_decel / (mu * gravity) - 1) < 1e-3 && scalar < 1e-12 * smoothing &&
              std::abs(tail_ratio - predicted_ratio) < 1e-7, "controlled BE high-speed and geometric low-speed limits");

    const auto mesh = brick(3, 1, 2, {1.2, .12, .6});
    constexpr SoftBodyMaterial law{2200, .3, 20};
    auto opt = trajectory_options();
    opt.friction_smoothing_velocity = smoothing;
    auto slider_mesh = mesh;
    for (auto& x : slider_mesh.vertices) x.y *= .25;
    auto slab = make(slider_mesh, {1.2e4, .3, law.density});
    add(slab, {{}, up, mu});
    initialize(slab, {}, {1.1, 0, 0}, -gravity * up);
    Audit audit(slab);
    double speed = 1.1, final = speed, sliding_error = 0;
    double late_increase = 0, low_speed_peak = 0;
    for (int n = 1; n <= 130; ++n) {
        const auto f = audit.step(slab, h, opt, "unforced sliding", n);
        if (!stepped(f, "unforced sliding", n)) break;
        final = f.velocity.x;
        if (speed > .25) {
            const double measured = (speed - final) / h;
            sliding_error = std::max(sliding_error, std::abs(measured - mu * gravity));
            check(final < speed && std::abs(measured - mu * gravity) < .25 * mu * gravity,
                  "fast deformable slab decelerates at Coulomb scale");
        } else {
            late_increase = std::max(late_increase, std::abs(final) - std::abs(speed));
            if (n > 70) low_speed_peak = std::max(low_speed_peak, std::abs(final));
        }
        speed = final;
    }
    // Convert the sum of nodal force tolerances to a one-step COM velocity
    // scale. This allows a reversal at the force-resolution floor.
    const double velocity_floor = 2 * h * (double(slab.node_count()) * opt.absolute_force_tolerance / audit.mass +
                                           opt.relative_force_tolerance * gravity);
    check(late_increase < velocity_floor && low_speed_peak < 1e-4 * smoothing &&
              std::abs(final) < 1e-5 * smoothing, "unforced slab decays monotonically to the elastic noise floor");
    std::cout << "Scalar tail ratio=" << tail_ratio << "; sliding max high-speed acceleration error="
              << sliding_error << " m/s^2; final COM vx=" << final
              << " m/s; largest late increase and tail speed=" << late_increase << '/' << low_speed_peak << " m/s\n";

    // Re-register a frictional plane within the existing capacity and reuse
    // the same body and audit scratch across the change in driving force.
    const auto saved_allocations = allocations;
    slab.clear_planes();
    add(slab, {{}, up, mu});
    check(allocations == saved_allocations, "clear and re-add within plane capacity allocate nothing");
    for (double eta : {.3, .6}) {
        for (double smooth : {.01, .0025}) {
            initialize(slab, {}, {}, -gravity * up);
            opt.friction_smoothing_velocity = smooth;
            double start = 0;
            Frame f{};
            for (int n = 1; n <= 165; ++n) {
                for (std::size_t i = 0; i < slab.node_count(); ++i)
                    slab.forces()[i] = (eta * mu * slab.masses()[i] * gravity) * axis[0];
                f = audit.step(slab, h, opt, "driven creep", n);
                if (!stepped(f, "driven creep", n)) break;
                if (n == 105) start = f.center.x;
            }
            const double exact = (eta / std::sqrt(1 - eta * eta)) * smooth;
            const double drift = (f.center.x - start) / (60 * h);
            check(std::abs(f.velocity.x / exact - 1) < .08 && std::abs(drift / exact - 1) < .08,
                  "driven steady velocity and post-transient drift match the creep scale");
            std::cout << "Friction eta=" << eta << " smoothing=" << smooth << " final/drift/oracle (m/s)="
                      << f.velocity.x << '/' << drift << '/' << exact << '\n';
        }
    }

    double slow_speed = 0;
    for (const auto& fixture : {std::array{.2, smoothing}, std::array{.2, .0025}, std::array{.56, smoothing}}) {
        const auto [angle, smooth] = fixture;
        const Quat q = *from_axis_angle(axis[2], -angle);
        const Vec3 along = rotate(q, axis[0]);
        auto angled = brick(2, 1, 1, {1.2, .12, .6});
        for (auto& x : angled.vertices) x = rotate(q, x);
        auto body = make(angled, law);
        add(body, {{}, rotate(q, up), mu});
        body.set_gravity(-gravity * up);
        Audit inclined(body);
        opt.friction_smoothing_velocity = smooth;
        bool accelerating = true;
        double last_speed = 0, window_start = 0;
        for (int n = 1; n <= 125; ++n) {
            const auto f = inclined.step(body, h, opt, "inclined slab", n);
            if (!stepped(f, "inclined slab", n)) break;
            const double speed_now = dot(f.velocity, along);
            if (n > 30) accelerating &= speed_now > last_speed;
            if (n == 85) window_start = speed_now;
            last_speed = speed_now;
        }
        const double eta = std::tan(angle) / mu;
        if (eta < 1) {
            const double expected = smooth * eta / std::sqrt(1 - eta * eta);
            check(std::abs(last_speed / expected - 1) < .12, "sub-threshold incline reaches regularized creep");
            if (slow_speed > 0) check(std::abs(last_speed / slow_speed - .25) < .04, "inclined creep scales with regularization");
            slow_speed = last_speed;
            std::cout << "Slow incline smoothing/speed/oracle (m/s)=" << smooth << '/' << last_speed << '/' << expected << '\n';
        } else {
            const double expected = gravity * (std::sin(angle) - mu * std::cos(angle));
            const double observed = (last_speed - window_start) / (40 * h);
            check(accelerating && std::abs(observed / expected - 1) < .08, "super-threshold incline accelerates downhill");
            std::cout << "Fast incline acceleration/oracle (m/s^2)=" << observed << '/' << expected << '\n';
        }
    }
}

void compare_orders(const Mesh& mesh, std::span<const SoftBodyPlane> planes, Vec3 shift, Vec3 g, std::string_view label) {
    constexpr int frames = 66;
    constexpr double h = .018;
    auto opt = trajectory_options();
    opt.friction_smoothing_velocity = .006;
    Field reference_x(frames * mesh.vertices.size()), reference_v(reference_x.size());
    std::array<std::size_t, 3> permutation{0, 1, 2};
    auto order = std::span(permutation).first(planes.size());
    bool baseline = true;
    double position_error = 0, velocity_error = 0, center_error = 0;
    int permutations = 0;
    do {
        auto body = make(mesh, {650, .3, 10});
        for (auto i : order) add(body, planes[i]);
        initialize(body, shift, {}, g);
        Audit audit(body);
        std::array<bool, 3> visited{};
        for (int n = 0; n < frames; ++n) {
            const auto f = audit.step(body, h, opt, label, n + 1);
            if (!stepped(f, label, n + 1)) return;
            for (std::size_t p = 0; p < order.size(); ++p) visited[p] |= f.active[p] > 0;
            Vec3 center{};
            for (std::size_t i = 0; i < body.node_count(); ++i) {
                const std::size_t slot = std::size_t(n) * body.node_count() + i;
                if (baseline) {
                    reference_x[slot] = body.positions()[i];
                    reference_v[slot] = body.velocities()[i];
                }
                position_error = std::max(position_error, norm(reference_x[slot] - body.positions()[i]));
                velocity_error = std::max(velocity_error, norm(reference_v[slot] - body.velocities()[i]));
                center = center + body.masses()[i] * reference_x[slot];
            }
            center_error = std::max(center_error, norm(f.center - center / audit.mass));
        }
        const auto used = std::span(visited).first(order.size());
        check(std::all_of(used.begin(), used.end(), [](bool hit) { return hit; }),
              "each permuted plane participates in the trajectory", label);
        baseline = false;
        ++permutations;
    } while (std::next_permutation(order.begin(), order.end()));

    // Use the requested gap allowance as the trajectory position scale and
    // its one-step velocity equivalent. There is no bitwise comparison.
    check(permutations == (planes.size() == 3 ? 6 : 2) && position_error <= opt.gap_tolerance &&
              center_error <= opt.gap_tolerance && velocity_error <= opt.gap_tolerance / h,
          "plane order agrees at solver-length and velocity scales", label);
    std::cout << "Permutation " << label << ' ' << permutations << " permutations max node/COM error (m)="
              << position_error << '/' << center_error << " max velocity error (m/s)=" << velocity_error << '\n';
}

void order_and_precision() {
    const auto cube = brick(1, 1, 1, {.4, .4, .4});
    const auto corner = corner_planes(0);
    compare_orders(cube, corner, {.17, .08, .23}, {-3, -gravity, -2}, "orthogonal corner order");
    const std::array trough{SoftBodyPlane{{}, {.5, std::sqrt(.75), 0}, .18},
                            SoftBodyPlane{{}, {-.5, std::sqrt(.75), 0}, .18}};
    compare_orders(cube, trough, {-.18, .27, 0}, {.04, -gravity, .3}, "frictional trough order");

    constexpr Vec3 shift{1e5, -2e5, 3e5}, extreme_shift{1e11, -2e11, 3e11};
    const auto small = brick(1, 1, 1, {.25, .25, .25});
    constexpr SoftBodyMaterial law{16, .3, 1.5};
    auto near = make(small, law), far = make(small, law);
    const SoftBodyPlane floor{{}, up, .35};
    add(near, floor);
    add(far, floor, shift);
    const Vec3 start{0, .125, 0}, velocity{.5, 0, 0}, g = -gravity * up;
    initialize(near, start, velocity, g);
    initialize(far, start + shift, velocity, g);
    Audit local(near), translated(far);
    const SoftBodyStepOptions defaults{};
    constexpr double h = .0625;
    double position_error = 0, velocity_error = 0, residual_error = 0;
    int impact = 0;
    for (int n = 1; n <= 100; ++n) {
        const auto a = local.step(near, h, defaults, "origin default trajectory", n);
        const auto b = translated.step(far, h, defaults, "translated default trajectory", n);
        if (!stepped(a, "origin default trajectory", n) || !stepped(b, "translated default trajectory", n)) break;
        if (impact == 0 && b.active[0] > 0) impact = n;
        for (std::size_t i = 0; i < near.node_count(); ++i) {
            position_error = std::max(position_error, norm((far.positions()[i] - shift) - near.positions()[i]));
            velocity_error = std::max(velocity_error, norm(far.velocities()[i] - near.velocities()[i]));
        }
        residual_error = std::max(residual_error, std::abs(a.residual - b.residual));
    }
    const double ulp = std::nextafter(shift.z, std::numeric_limits<double>::infinity()) - shift.z;
    const double positional_budget = 128 * ulp;
    // Allow accumulated rounded increments and normal-contact feedback.
    // Every individual step still uses unmodified default tolerances.
    check(impact > 0 && position_error <= positional_budget && velocity_error <= positional_budget / h &&
              residual_error < 2 * defaults.absolute_force_tolerance, "default-tolerance translated trajectory agrees to ULP scale");
    std::cout << "Translated impact frame=" << impact << " position/velocity/balance defects="
              << position_error << '/' << velocity_error << '/' << residual_error << '\n';

    auto extreme = make(small, {1.6e-4, .3, 1.5e-5});
    const Vec3 normal = Vec3{1, 3, 2} / std::sqrt(14.);
    initialize(extreme, extreme_shift, -.08 * normal, -gravity * normal);
    add(extreme, {{.0015, 0, 0}, normal}, extreme_shift);
    Audit extreme_audit(extreme);
    extreme.forces()[0] = {1e-10, -2e-10, 3e-10};
    const double spacing = std::nextafter(extreme_shift.z, std::numeric_limits<double>::infinity()) - extreme_shift.z;
    const auto rejected = extreme_audit.step(extreme, h, defaults, "world precision boundary", 1);
    check(spacing > defaults.gap_tolerance && rejected.result.status == Status::NoConvergence &&
              rejected.result.max_penetration > defaults.gap_tolerance &&
              rejected.result.force_residual <= defaults.absolute_force_tolerance,
          "extreme oblique contact fails honestly with unchanged default gap allowance");
    std::cout << "Extreme spacing=" << spacing << " m status=" << int(rejected.result.status)
              << " force/gap=" << rejected.result.force_residual << '/' << rejected.result.max_penetration << '\n';
}

} // namespace

int main() {
    try {
        std::cout << std::setprecision(8);
        free_fall_and_ringdown();
        containers();
        tangential_trajectories();
        order_and_precision();
        check(setup_allocations > 0, "creation and registration exercise the allocation counter");
    } catch (const std::exception& error) {
        check(false, error.what());
    }
    std::cout << checks - failures << '/' << checks << " checks passed, " << calls << " step calls, "
              << rollbacks << " rollbacks, " << step_allocations << " step allocations, "
              << setup_allocations << " creation/registration allocations\n";
    return failures != 0;
}
