#pragma once

#include "physics/math/mat3.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>

namespace physics::softbody::fem {

using math::Mat3;
using math::Vec3;
using Vector9 = std::array<double, 9>;
using Matrix9 = std::array<Vector9, 9>;
inline constexpr double eps = std::numeric_limits<double>::epsilon();
inline constexpr double roundoff = 64 * eps;

inline bool positive(double x) {
    return x > 0 && std::isfinite(x);
}
inline bool nonnegative(double x) {
    return x >= 0 && std::isfinite(x);
}
inline bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline bool same(Vec3 a, Vec3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}
inline double magnitude(Vec3 v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

inline Vec3 column(const Mat3& a, std::size_t j) {
    return {a(0, j), a(1, j), a(2, j)};
}
inline Mat3 columns(Vec3 a, Vec3 b, Vec3 c) {
    return Mat3{{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}};
}
inline Mat3 diagonal(double d) {
    return Mat3::diagonal({d, d, d});
}
inline Mat3 plus(const Mat3& a, const Mat3& b) {
    return columns(column(a, 0) + column(b, 0), column(a, 1) + column(b, 1), column(a, 2) + column(b, 2));
}
inline Mat3 times(double scale, const Mat3& a) {
    return columns(scale * column(a, 0), scale * column(a, 1), scale * column(a, 2));
}
inline Mat3 divide(const Mat3& a, double scale) {
    return columns(column(a, 0) / scale, column(a, 1) / scale, column(a, 2) / scale);
}
inline Mat3 cofactor(const Mat3& a) {
    const Vec3 x = column(a, 0), y = column(a, 1), z = column(a, 2);
    return columns(cross(y, z), cross(z, x), cross(x, y));
}
inline double trace(const Mat3& a) {
    return a(0, 0) + a(1, 1) + a(2, 2);
}
inline double determinant(const Mat3& a) {
    return dot(column(a, 0), cross(column(a, 1), column(a, 2)));
}
inline bool finite(const Mat3& a) {
    return finite(column(a, 0)) && finite(column(a, 1)) && finite(column(a, 2));
}
inline double frobenius_product(const Mat3& a, const Mat3& b) {
    return dot(column(a, 0), column(b, 0)) + dot(column(a, 1), column(b, 1)) + dot(column(a, 2), column(b, 2));
}
inline double frobenius_norm(const Mat3& a) {
    if (!finite(a)) return std::numeric_limits<double>::infinity();
    const double scale = std::max({magnitude(column(a, 0)), magnitude(column(a, 1)), magnitude(column(a, 2))});
    if (scale == 0) return 0;
    const Mat3 scaled = divide(a, scale);
    return scale * std::sqrt(frobenius_product(scaled, scaled));
}

// Positive, finite factors. Delay the exponent until the complete product
// so a representable mass, stiffness scale, or volume survives scaling.
inline double positive_product(std::initializer_list<double> factors) {
    int exponent = 0;
    double fraction = 1;
    for (double factor : factors) {
        int part = 0;
        fraction *= std::frexp(factor, &part);
        exponent += part;
    }
    return std::scalbn(fraction, exponent);
}

// Column-major vectorization matching physical_hessian() and diagonal_block() indexing.
inline Vector9 flatten(const Mat3& a) {
    Vector9 v{};
    for (std::size_t j = 0; j < 3; ++j)
        for (std::size_t i = 0; i < 3; ++i)
            v[3 * j + i] = a(i, j);
    return v;
}

// Evaluates V * unflatten(H_projected * flatten(dF)) in fixed row-major accumulation order.
inline Mat3 apply_projected_hessian(const Matrix9& h, const Mat3& gradient, double volume) {
    const auto g = flatten(gradient);
    Vector9 product{};
    for (std::size_t i = 0; i < product.size(); ++i)
        for (std::size_t j = 0; j < g.size(); ++j)
            product[i] += h[i][j] * g[j];
    return times(volume, columns({product[0], product[1], product[2]},
                                 {product[3], product[4], product[5]},
                                 {product[6], product[7], product[8]}));
}

inline double log_remainder(double x) {
    if (std::abs(x) > 1.0 / 16) return x - std::log1p(x);
    // Factor out the quadratic leading term. The first omitted power is x^17.
    double power = x * x, sum = 0.5 * power;
    for (int degree = 3; degree <= 16; ++degree) {
        power *= -x;
        sum += power / degree;
    }
    return sum;
}

struct Strain {
    Mat3 f{}, cof{}, difference{};
    double metric = 0, metric_shift = 0, determinant_shift = 0;
    double shear_shift = 0;
};

inline std::optional<Strain> strain(const Mat3& a) {
    if (!finite(a)) return {};
    const Mat3 f = plus(Mat3::identity(), a);
    const Mat3 cf = cofactor(f);
    const double ic = frobenius_product(f, f), j = dot(column(f, 0), column(cf, 0));
    if (!std::isfinite(ic) || !std::isfinite(j)) return {};
    Strain s{f, cf, plus(f, times(-1, cf)), ic, ic - 3, j - 1, (ic - 3) - 2 * (j - 1)};
    if (std::max({magnitude(column(a, 0)), magnitude(column(a, 1)), magnitude(column(a, 2))}) <= 0.25) {
        // Expand the invariants and F-cof(F) at F=I using the unrounded A.
        const Mat3 ca = cofactor(a);
        const double tr = trace(a), squared = frobenius_product(a, a);
        const double nonlinear = trace(ca) + determinant(a);
        s.metric_shift = 2 * tr + squared;
        s.determinant_shift = tr + nonlinear;
        s.shear_shift = squared - 2 * nonlinear;
        s.difference = plus(plus(a, transpose(a)), plus(diagonal(-tr), times(-1, ca)));
    }
    return s;
}

// Rest-normalized Smith, de Goes, and Kim (2018), Eq. 14. In these
// expressions mu is physical and the other two moduli are reparameterized.
inline double energy(const Strain& s, double mu, double mu_bar, double lambda_bar) {
    return 0.5 * mu * s.shear_shift + (0.5 * lambda_bar * s.determinant_shift) * s.determinant_shift +
           (0.5 * mu_bar) * log_remainder(s.metric_shift / 4);
}

inline Mat3 stress(const Strain& s, double mu, double mu_bar, double lambda_bar) {
    const double logarithmic = mu_bar * (s.metric_shift / 4 / (1 + s.metric));
    return plus(times(mu, s.difference),
                plus(times(lambda_bar * s.determinant_shift, s.cof), times(logarithmic, s.f)));
}

// Incremental density Psi(F + dF) - Psi(F), expanded analytically to avoid subtracting Psi(F) near rest.
inline double elastic_change(const Strain& s, const Mat3& delta, double mu, double mu_bar, double lambda_bar) {
    const Vec3 a = column(delta, 0), b = column(delta, 1), c = column(delta, 2);
    const double high = dot(column(s.f, 0), cross(b, c)) + dot(column(s.f, 1), cross(c, a)) +
                        dot(column(s.f, 2), cross(a, b)) + dot(a, cross(b, c));
    const double delta_j = frobenius_product(s.cof, delta) + high;
    const double square = frobenius_product(delta, delta);
    const double delta_ic = 2 * frobenius_product(s.f, delta) + square;
    const double denominator = 1 + s.metric;
    // Cancel the common linear shear and volume terms before summing.
    const double shear_change = square - 2 * high + 2 * frobenius_product(s.difference, delta);
    return (0.5 * mu) * shear_change +
           (0.5 * mu_bar) * ((s.metric_shift / 4 / denominator) * delta_ic + log_remainder(delta_ic / denominator)) +
           (lambda_bar * (s.determinant_shift + 0.5 * delta_j)) * delta_j;
}

inline Matrix9 physical_hessian(const Strain& s, double mu, double mu_bar, double lambda_bar) {
    Matrix9 h{};
    const double denominator = 1 + s.metric;
    const double shear = mu_bar * (s.metric / denominator);
    const double volumetric_gradient = lambda_bar * s.determinant_shift - mu;
    const auto radial = flatten(divide(s.f, denominator)), cof = flatten(s.cof);
    for (std::size_t i = 0; i < 9; ++i) {
        const double radial_weight = 2 * (mu_bar * radial[i]);
        const double volume_weight = lambda_bar * cof[i];
        for (std::size_t j = i; j < 9; ++j)
            h[i][j] = h[j][i] = (i == j ? shear : 0) + volume_weight * cof[j] + radial_weight * radial[j];
    }
    // d(cof F)/dF contributes cross-column skew blocks weighted by dPsi/dJ.
    const auto add_skew = [&](std::size_t a, std::size_t b, Vec3 v) {
        const Mat3 skew{{{0, -v.z, v.y}, {v.z, 0, -v.x}, {-v.y, v.x, 0}}};
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                h[3 * a + i][3 * b + j] += volumetric_gradient * skew(i, j);
                h[3 * b + j][3 * a + i] = h[3 * a + i][3 * b + j];
            }
        }
    };
    add_skew(0, 1, -column(s.f, 2));
    add_skew(0, 2, column(s.f, 1));
    add_skew(1, 2, -column(s.f, 0));
    return h;
}

inline bool project(Matrix9 h, Matrix9& projected, bool& clamped) {
    double scale = 0;
    for (const auto& row : h) {
        for (double x : row) {
            if (!std::isfinite(x)) return false;
            scale = std::max(scale, std::abs(x));
        }
    }
    clamped = false;
    if (scale == 0) {
        projected = {};
        return true;
    }
    for (auto& row : h)
        for (double& x : row)
            x /= scale;
    Matrix9 modes{};
    for (std::size_t i = 0; i < 9; ++i)
        modes[i][i] = 1;
    // Cyclic Jacobi on the scaled symmetric matrix. Accumulate eigenvectors
    // by columns, then reconstruct only the nonnegative spectrum.
    for (int sweep = 0; sweep < 40; ++sweep) {
        bool rotated = false;
        for (std::size_t p = 0; p < 9; ++p) {
            for (std::size_t q = p + 1; q < 9; ++q) {
                const double off = h[p][q];
                if (std::abs(off) <= 8 * eps) continue;
                rotated = true;
                const double gap = 0.5 * (h[q][q] - h[p][p]);
                // Rutishauser's half-angle tangent avoids cancellation in gap +/- hypot(gap, off).
                const double tangent = off / (gap + std::copysign(std::hypot(gap, off), gap));
                const double cosine = 1 / std::hypot(1.0, tangent), sine = cosine * tangent;
                h[p][p] -= tangent * off;
                h[q][q] += tangent * off;
                h[p][q] = h[q][p] = 0;
                for (std::size_t k = 0; k < 9; ++k) {
                    if (k != p && k != q) {
                        const double kp = h[k][p], kq = h[k][q];
                        h[k][p] = h[p][k] = cosine * kp - sine * kq;
                        h[k][q] = h[q][k] = sine * kp + cosine * kq;
                    }
                    const double vp = modes[k][p], vq = modes[k][q];
                    modes[k][p] = cosine * vp - sine * vq;
                    modes[k][q] = sine * vp + cosine * vq;
                }
            }
        }
        if (rotated) continue;
        Vector9 eigenvalues{};
        for (std::size_t k = 0; k < 9; ++k) {
            clamped |= h[k][k] < 0;
            eigenvalues[k] = std::max(h[k][k], 0.0);
        }
        for (std::size_t i = 0; i < 9; ++i) {
            for (std::size_t j = i; j < 9; ++j) {
                double entry = 0;
                for (std::size_t k = 0; k < 9; ++k)
                    entry += (modes[i][k] * eigenvalues[k]) * modes[j][k];
                entry *= scale;
                if (!std::isfinite(entry)) return false;
                projected[i][j] = projected[j][i] = entry;
            }
        }
        return true;
    }
    return false;
}

// Nodal 3x3 diagonal stiffness block for the block-Jacobi Cholesky preconditioner.
inline Mat3 diagonal_block(const Matrix9& h, Vec3 b, double volume) {
    const std::array b_components{b.x, b.y, b.z};
    Mat3 block = Mat3::zero();
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double value = 0;
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t c = 0; c < 3; ++c)
                    value += (b_components[a] * h[3 * a + i][3 * c + j]) * b_components[c];
            block(i, j) = block(j, i) = volume * value;
        }
    }
    return block;
}

inline std::optional<Mat3> cholesky(const Mat3& a) {
    if (!finite(a)) return {};
    Mat3 lower = Mat3::zero();
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double value = a(i, j);
            for (std::size_t k = 0; k < j; ++k)
                value -= lower(i, k) * lower(j, k);
            if (i == j) {
                if (!positive(value)) return {};
                lower(i, i) = std::sqrt(value);
            } else {
                lower(i, j) = value / lower(j, j);
            }
        }
    }
    return lower;
}

inline Vec3 substitute(const Mat3& l, Vec3 rhs) {
    const double a = rhs.x / l(0, 0);
    const double b = (rhs.y - l(1, 0) * a) / l(1, 1);
    const double c = (rhs.z - l(2, 0) * a - l(2, 1) * b) / l(2, 2);
    const double z = c / l(2, 2);
    const double y = (b - l(2, 1) * z) / l(1, 1);
    return {(a - l(1, 0) * y - l(2, 0) * z) / l(0, 0), y, z};
}

// Augmented Lagrangian normal contact force (compression >= 0).
inline double reaction(double stiffness, double multiplier, double gap) {
    return std::max(0.0, multiplier - stiffness * gap);
}

inline Vec3 tangent(Vec3 v, Vec3 normal) {
    return v - dot(v, normal) * normal;
}
inline double slip_radius(Vec3 slip, double smoothing) {
    return std::hypot(length(slip), smoothing);
}

// The current residual validated the reference radius. Rationalize the
// difference using the original d, which can be lost in (t + d) - t.
// Scale before summing to avoid overflow even when both radii are finite.
[[nodiscard]] inline std::optional<double> slip_radius_change(Vec3 t, Vec3 d, double smoothing) {
    const Vec3 next = t + d;
    const double r0 = slip_radius(t, smoothing), r1 = slip_radius(next, smoothing);
    if (!positive(r1)) return std::nullopt;
    const double radius = std::max(r0, r1);
    const Vec3 ratio = (t / radius + next / radius) / (r0 / radius + r1 / radius);
    return dot(ratio, d);
}

inline void add_dyad(Mat3& block, double scale, Vec3 v) {
    const std::array components{v.x, v.y, v.z};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j <= i; ++j)
            block(j, i) = block(i, j) = block(i, j) + (scale * components[i]) * components[j];
}

struct Material {
    double mu, bulk, mu_bar, lambda_bar;
};

enum class MaterialStatus { Valid, Invalid, NumericalFailure };

inline MaterialStatus prepare_material(const SoftBodyMaterial& material, Material& out) {
    const double young = material.youngs_modulus, nu = material.poisson_ratio, density = material.density;
    if (!positive(young) || !(-1 < nu && nu < 0.5) || !positive(density)) return MaterialStatus::Invalid;
    const double mu = young / (2 * (1 + nu)), bulk = young / (3 * (1 - 2 * nu));
    const double lambda = mu * ((2 * nu) / (1 - 2 * nu));
    const double mu_bar = (4.0 / 3.0) * mu, lambda_bar = bulk + mu / 6;
    const double alpha = 1 + mu / lambda_bar;
    // 3K/(2mu) with a common Young's modulus canceled before division.
    const double ratio = (1 + nu) / (1 - 2 * nu);
    if (!positive(mu) || !positive(bulk) || !std::isfinite(lambda) || !positive(mu_bar) || !positive(lambda_bar) ||
        !(alpha > 1) || !std::isfinite(alpha) || !(roundoff * std::max(ratio, 1 / ratio) < 1))
        return MaterialStatus::NumericalFailure;
    out = {mu, bulk, mu_bar, lambda_bar};
    return MaterialStatus::Valid;
}

struct ReferenceElement {
    Mat3 rest_edges, inverse;
    std::array<Vec3, 4> shape_gradient;
    double longest_edge, volume;

    std::optional<Mat3> pose_strain(const TetrahedronIndices&, std::span<const Vec3> rest,
                                    std::span<const Vec3> pose) const;
};

enum class ElementStatus { Valid, Degenerate, NumericalFailure };

inline ElementStatus prepare_element(const TetrahedronIndices& tet, std::span<const Vec3> rest,
                                     ReferenceElement& out) {
    const Vec3 origin = rest[tet[0]];
    const Mat3 dm = columns(rest[tet[1]] - origin, rest[tet[2]] - origin, rest[tet[3]] - origin);
    double longest = 0;
    for (std::size_t i = 1; i < tet.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            longest = std::max(longest, length(rest[tet[i]] - rest[tet[j]]));
    if (!finite(dm) || !std::isfinite(longest)) return ElementStatus::NumericalFailure;
    if (longest == 0) return ElementStatus::Degenerate;
    const Mat3 scaled = divide(dm, longest);
    const double d = determinant(scaled);
    if (!std::isfinite(d)) return ElementStatus::NumericalFailure;
    if (d <= roundoff) return ElementStatus::Degenerate;
    const Mat3 inverse = divide(divide(transpose(cofactor(scaled)), d), longest);
    const double volume = positive_product({d / 6, longest, longest, longest});
    if (!finite(inverse) || !positive(volume)) return ElementStatus::NumericalFailure;
    const double inverse_norm = frobenius_norm(inverse);
    const double condition = frobenius_norm(dm) * inverse_norm;
    if (!std::isfinite(condition)) return ElementStatus::NumericalFailure;
    // This SE(3)-invariant bound limits quadratic pullback amplification,
    // not the spectrum of any particular nodal stiffness matrix.
    constexpr double condition_limit = 0x1p23;
    const double inverse_error =
        std::max(frobenius_norm(plus(dm * inverse, diagonal(-1))), frobenius_norm(plus(inverse * dm, diagonal(-1))));
    if (!(condition < condition_limit) || !(inverse_error <= roundoff * condition)) return ElementStatus::Degenerate;
    const auto inv_transpose = transpose(inverse);
    const Vec3 b1 = column(inv_transpose, 0), b2 = column(inv_transpose, 1), b3 = column(inv_transpose, 2);
    const std::array gradients{-(b1 + b2 + b3), b1, b2, b3};
    out = {dm, inverse, gradients, longest, volume};
    return ElementStatus::Valid;
}

inline std::optional<Mat3> ReferenceElement::pose_strain(const TetrahedronIndices& tet, std::span<const Vec3> rest,
                                                         std::span<const Vec3> pose) const {
    const Vec3 offset = pose[tet[0]] - rest[tet[0]];
    if (!finite(offset)) return {};
    // Relative displacements preserve microstrain. At large translations,
    // subtract world-space edges first so translation does not bury them.
    const bool near = length(offset) <= longest_edge;
    const auto edge = [&](std::size_t j) {
        return near ? (pose[tet[j + 1]] - rest[tet[j + 1]]) - offset
                    : (pose[tet[j + 1]] - pose[tet[0]]) - column(rest_edges, j);
    };
    const Mat3 a = columns(edge(0), edge(1), edge(2)) * inverse;
    return finite(a) ? std::optional{a} : std::nullopt;
}

} // namespace physics::softbody::fem
