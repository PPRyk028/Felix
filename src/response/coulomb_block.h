#pragma once

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>

namespace physics::response::detail {

using dynamics::RigidBody;
using math::Vec3;

inline constexpr double eps = std::numeric_limits<double>::epsilon();
inline constexpr double roundoff = 64 * eps;

struct Vec2 { double x{}, y{}; };
constexpr Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
constexpr Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
constexpr Vec2 operator-(Vec2 a) { return {-a.x, -a.y}; }
constexpr Vec2 operator*(double s, Vec2 a) { return {s * a.x, s * a.y}; }
constexpr Vec2 operator/(Vec2 a, double s) { return {a.x / s, a.y / s}; }
constexpr double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline double norm(Vec2 a) { return std::hypot(a.x, a.y); }
constexpr Vec2 tangent(Vec3 a) { return {a.y, a.z}; }
constexpr Vec3 components(double n, Vec2 t) { return {n, t.x, t.y}; }

struct Sym2 {
    double a{}, c{}, d{};
    constexpr Vec2 operator*(Vec2 x) const { return {a * x.x + c * x.y, c * x.x + d * x.y}; }
};

inline bool finite(Vec2 a) { return std::isfinite(a.x) && std::isfinite(a.y); }
inline bool finite(Vec3 a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

// Kahan's FMA compensation recovers the rounding tail of k.c * k.c near cancellation.
inline double determinant(Sym2 k) {
    const double square = k.c * k.c;
    return std::fma(k.a, k.d, -square) + std::fma(-k.c, k.c, square);
}

// Rescaling by max(k.a, k.d) avoids determinant overflow/underflow, including for
// large shifts in disk_minimizer(). Requires a strictly positive determinant.
inline std::optional<Vec2> solve2(Sym2 k, Vec2 rhs) {
    const double scale = std::max(k.a, k.d);
    k = {k.a / scale, k.c / scale, k.d / scale};
    rhs = rhs / scale;
    const double det = determinant(k);
    if (!(det > 0.0)) return {};
    const Vec2 answer{std::fma(k.d, rhs.x, -k.c * rhs.y) / det,
                      std::fma(k.a, rhs.y, -k.c * rhs.x) / det};
    if (!finite(answer)) return {};
    return answer;
}

// Compute x / (a*b) without requiring the intermediate product or reciprocal
// to be representable. Both divisors are positive and finite.
inline double divide_product(double x, double a, double b) {
    int ex = 0, ea = 0, eb = 0;
    const double mx = std::frexp(x, &ex), ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
    return std::scalbn(mx / (ma * mb), ex - ea - eb);
}

inline std::optional<Vec2> disk_minimizer(Sym2 k, Vec2 b, double radius) {
    // Ktt has already been certified SPD by assembly.
    if (!finite(b) || !std::isfinite(radius)) return {};
    const double scale = std::max(k.a, k.d);
    k = {k.a / scale, k.c / scale, k.d / scale};
    if (radius == 0.0 || (b.x == 0.0 && b.y == 0.0)) return Vec2{};
    if (const auto stick = solve2(k, -b / scale); stick && norm(*stick) <= radius) return stick;

    const Vec2 rhs{divide_product(-b.x, scale, radius), divide_product(-b.y, scale, radius)};
    double hi = norm(rhs);
    if (!(hi > 0.0) || !std::isfinite(hi)) return {};
    // Since lambda_max(k) <= trace(k), the unit-norm shift lies in [max(0, ||rhs|| - trace(k)), ||rhs||].
    double lo = std::max(0.0, hi - (k.a + k.d));
    double shift = std::midpoint(lo, hi);
    for (int iteration = 0; iteration < 64; ++iteration) {
        const Sym2 shifted{k.a + shift, k.c, k.d + shift};
        const auto direction = solve2(shifted, rhs);
        if (!direction) return {};
        const double h = norm(*direction);
        if (!(h > 0.0) || !std::isfinite(h)) return {};
        if (std::abs(h - 1.0) <= 16 * eps) {
            return radius * (h > 1.0 ? *direction / h : *direction);
        }
        if (h > 1.0) lo = shift;
        else hi = shift;
        // A small absolute shift bracket can still have a large radial error
        // on an ill-conditioned matrix. Exhaust it without claiming a solution.
        if (hi - lo <= 4 * eps * std::max(1.0, hi)) {
            const auto feasible = solve2({k.a + hi, k.c, k.d + hi}, rhs);
            if (!feasible) return {};
            const double h_hi = norm(*feasible);
            if (std::abs(h_hi - 1.0) > 16 * eps) return {};
            return radius * (h_hi > 1.0 ? *feasible / h_hi : *feasible);
        }
        double proposal = std::midpoint(lo, hi);
        if (const auto slope = solve2(shifted, *direction)) {
            // Newton on psi = 1/h - 1, using -inverse(shifted)*direction.
            const double curvature = dot(*direction / h, *slope);
            const double step = h * ((h - 1.0) / curvature);
            const double next = shift + step;
            if (next > lo && next < hi) proposal = next;
        }
        shift = proposal;
    }
    return {};
}

struct Block {
    double nn{};
    Vec2 nt{};
    Sym2 tt{};
    Vec2 coupling{}; // inverse(Ktt) * Ktn
    double schur{};

    Vec3 operator*(Vec3 lambda) const {
        return components(nn * lambda.x + dot(nt, tangent(lambda)), lambda.x * nt + tt * tangent(lambda));
    }
};

struct Residual { double value{}, impulse_speed{}; };

// Express normal complementarity and Coulomb cone projection residuals in velocity units.
inline std::optional<Residual> natural_residual(const Block& k, Vec3 lambda, Vec3 w, double mu) {
    const double normal_speed = k.nn * lambda.x;
    if (!finite(w) || !std::isfinite(normal_speed)) return {};
    const double rn = std::abs(std::min(w.x, normal_speed));
    if (mu == 0) return Residual{rn, normal_speed};

    const double kt = std::midpoint(k.tt.a, k.tt.d);
    const double radius = kt * (mu * lambda.x);
    const Vec2 scaled = kt * tangent(lambda);
    const double impulse_speed = norm(scaled);
    if (!std::isfinite(radius) || !std::isfinite(impulse_speed)) return {};
    Vec2 projection{};
    if (radius > 0) {
        const Vec2 trial = scaled - tangent(w);
        const double h = norm(trial);
        if (!std::isfinite(h)) return {};
        projection = h <= radius ? trial : radius * (trial / h);
    }
    const double value = std::max(rn, norm(scaled - projection));
    if (!std::isfinite(value)) return {};
    return Residual{value, std::max(normal_speed, impulse_speed)};
}

inline std::optional<double> normal_impulse(double gap_speed, double inverse_mass) {
    if (gap_speed >= 0) return 0.0;
    const double impulse = -gap_speed / inverse_mass;
    if (!(impulse > 0) || !std::isfinite(impulse)) return {};
    return impulse;
}

struct Sample { Vec3 lambda, w; };

inline std::optional<Sample> sample_phi(const Block& k, Vec3 c, double mu, double normal) {
    const auto t = disk_minimizer(k.tt, tangent(c) + normal * k.nt, mu * normal);
    if (!t) return {};
    const Vec3 lambda = components(normal, *t), w = c + k * lambda;
    if (!finite(w)) return {};
    return Sample{lambda, w};
}

inline bool certified(const Block& k, Vec3 c, double mu, Sample sample) {
    const auto residual = natural_residual(k, sample.lambda, sample.w, mu);
    const double scale = std::max(std::abs(c.x), norm(tangent(c)));
    return residual && std::isfinite(scale) && residual->value <= roundoff * std::max(scale, residual->impulse_speed);
}

// K and mu are already validated. Phi can be nonmonotone: prefer certified
// stick, then find one certified sliding root without a smallest-root claim.
inline std::optional<Vec3> solve_coupled_block3(const Block& k, Vec3 c, double mu) {
    const auto initial = normal_impulse(c.x, k.nn);
    if (!initial) return {};
    if (*initial == 0) return Vec3{};
    if (k.nt.x == 0 && k.nt.y == 0) {
        const auto sample = sample_phi(k, c, mu, *initial);
        if (sample && certified(k, c, mu, *sample)) return sample->lambda;
        return {};
    }
    // Coupled stick candidate via the tangential Schur complement; accept only inside the cone.
    if (const auto t0 = solve2(k.tt, -tangent(c))) {
        const double n = (-c.x - dot(k.nt, *t0)) / k.schur;
        const Vec3 stick = components(n, *t0 - n * k.coupling);
        if (n > 0 && finite(stick) && norm(tangent(stick)) <= mu * n &&
            certified(k, c, mu, {stick, c + k * stick})) return stick;
    }
    Sample lo{{}, c}, hi{};
    double upper = *initial;
    for (int expansion = 0; ; ++expansion) {
        const auto sample = sample_phi(k, c, mu, upper);
        if (!sample) return {};
        if (certified(k, c, mu, *sample)) return sample->lambda;
        if (sample->w.x >= 0) {
            hi = *sample;
            break;
        }
        if (expansion == 128 || upper > 0.5 * std::numeric_limits<double>::max()) return {};
        lo = *sample;
        upper *= 2;
    }
    for (int step = 0; step < 96; ++step) {
        const double left = lo.lambda.x, right = hi.lambda.x, width = right - left;
        double candidate = std::midpoint(left, right);
        if (!(candidate > left && candidate < right)) break;
        // Every other midpoint guarantees bracket contraction even across a flat plateau.
        const double df = hi.w.x - lo.w.x;
        if (step % 2 == 0 && std::isnormal(df)) {
            const double secant = left + (-lo.w.x / df) * width;
            if (secant > left + width / 8 && secant < right - width / 8) candidate = secant;
        }
        const auto sample = sample_phi(k, c, mu, candidate);
        if (!sample) return {};
        if (certified(k, c, mu, *sample)) return sample->lambda;
        if (sample->w.x < 0) lo = *sample;
        else hi = *sample;
    }
    return {};
}

// Computes the updated total impulse from the invariant base speed c = w - K * lambda;
// callers apply (*next - accumulated_impulse) so decreasing loads can retract prior impulse.
[[nodiscard]] inline std::optional<Vec3> next_contact_impulse(
    const Block& block, Vec3 current_speed, Vec3 accumulated_impulse, double friction) {
    if (friction > 0) {
        const Vec3 c = current_speed - block * accumulated_impulse;
        if (!finite(c)) return {};
        return solve_coupled_block3(block, c, friction);
    }
    const double c = current_speed.x - block.nn * accumulated_impulse.x;
    if (!std::isfinite(c)) return {};
    const auto next = normal_impulse(c, block.nn);
    if (!next) return {};
    // A rounded subnormal quotient may be nonzero yet leave
    // a residual, as with -2*denorm_min / 3.
    if (c < 0 && std::fpclassify(c) == FP_SUBNORMAL &&
        std::abs(std::fma(block.nn, *next, c)) > roundoff * std::abs(c)) return {};
    return Vec3{*next, 0, 0};
}

inline double compliance(const RigidBody& body, bool fixed, Vec3 n) {
    if (fixed) return 0.0;
    const Vec3 v = rotate(conjugate(body.orientation), n);
    const Vec3 d = body.mass_properties.local_inverse_inertia_diagonal();
    const double x = v.x * v.x, y = v.y * v.y, z = v.z * v.z;
    return d.x * (y + z) + d.y * (z + x) + d.z * (x + y);
}

struct Frame {
    Vec3 n{}, t1{}, t2{};

    Vec3 coordinates(Vec3 p, bool frictional) const {
        return frictional ? Vec3{dot(p, n), dot(p, t1), dot(p, t2)} : Vec3{dot(p, n), 0, 0};
    }
    Vec3 tangential(Vec3 lambda) const { return lambda.y * t1 + lambda.z * t2; }
};

inline Frame contact_frame(Vec3 n, bool frictional) {
    if (!frictional) return {n};
    const Vec3 seed = std::abs(n.x) <= std::min(std::abs(n.y), std::abs(n.z)) ? Vec3{1, 0, 0} :
                      std::abs(n.y) <= std::abs(n.z) ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
    // The least-aligned axis has a nonzero, well-conditioned projection.
    const Vec3 t = *normalized(seed - dot(n, seed) * n);
    return {n, t, cross(n, t)};
}

inline bool cone_feasible(Vec3 lambda, double mu) {
    const double radius = mu * lambda.x, t = norm(tangent(lambda));
    return lambda.x >= 0 && std::isfinite(radius) &&
           (radius == 0 ? t == 0 : t / radius <= 1 + roundoff);
}

} // namespace physics::response::detail
