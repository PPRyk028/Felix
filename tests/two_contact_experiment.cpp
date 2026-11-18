// Experimental two-contact normal constraints. Test-only; not a production solver.
#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/contact.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string_view>

namespace {

using physics::dynamics::MassProperties;
using physics::dynamics::RigidBody;
using physics::geometry::ContactGeometry;
using physics::geometry::ContactPoint;
using physics::math::Vec3;
using physics::math::cross;
using physics::math::dot;
using physics::math::rotate;

using Pair = std::array<double, 2>;
using Matrix = std::array<Pair, 2>;
using Contacts = std::array<ContactGeometry, 2>;

int checks = 0;
// All fixtures use order-one lengths, masses and speeds. Allow for the
// accumulated floating-point error in the transformed and iterative checks.
constexpr double fixture_tolerance = 1e-10;

void require(bool condition, std::string_view message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

bool near(double a, double b) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= fixture_tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

bool near(Vec3 a, Vec3 b) {
    return near(a.x, b.x) && near(a.y, b.y) && near(a.z, b.z);
}

struct System {
    Matrix k{};
    Pair u{};
    Vec3 normal{};
    std::array<Vec3, 2> arm_a{};
    std::array<Vec3, 2> arm_b{};
};

Pair final_speed(const System& system, Pair lambda) {
    return {
        system.u[0] + system.k[0][0] * lambda[0] + system.k[0][1] * lambda[1],
        system.u[1] + system.k[1][0] * lambda[0] + system.k[1][1] * lambda[1]
    };
}

System make_system(const RigidBody& a, const RigidBody& b, const Contacts& contacts) {
    System system;
    system.normal = rotate(a.orientation, contacts[0].normal_a);
    const auto inv_a = a.mass_properties.inverse_mass();
    const auto inv_b = b.mass_properties.inverse_mass();
    const auto inertia_a = physics::dynamics::world_inverse_inertia(a);
    const auto inertia_b = physics::dynamics::world_inverse_inertia(b);
    std::array<Vec3, 2> cross_a{};
    std::array<Vec3, 2> cross_b{};

    require(near(dot(system.normal, system.normal), 1.0), "Unit contact normal");
    for (int i = 0; i < 2; ++i) {
        require(near(rotate(a.orientation, contacts[i].normal_a), system.normal), "Shared normal");
        system.arm_a[i] = rotate(a.orientation, contacts[i].point.local_point_a);
        system.arm_b[i] = rotate(b.orientation, contacts[i].point.local_point_b);
        const Vec3 delta = (b.position - a.position) + (system.arm_b[i] - system.arm_a[i]);
        require(near(dot(delta, system.normal), contacts[i].point.separation), "Signed gap");
        require(near(cross(delta, system.normal), Vec3{}), "Matching tangential anchors");
        cross_a[i] = cross(system.arm_a[i], system.normal);
        cross_b[i] = cross(system.arm_b[i], system.normal);

        const Vec3 point_a = a.mass_properties.is_static() ? Vec3{} :
            a.linear_velocity + cross(a.angular_velocity, system.arm_a[i]);
        const Vec3 point_b = b.mass_properties.is_static() ? Vec3{} :
            b.linear_velocity + cross(b.angular_velocity, system.arm_b[i]);
        system.u[i] = dot(point_b - point_a, system.normal);
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            system.k[i][j] = inv_a + inv_b +
                dot(cross_a[i], inertia_a * cross_a[j]) +
                dot(cross_b[i], inertia_b * cross_b[j]);
        }
    }
    const auto& k = system.k;
    require(near(k[0][1], k[1][0]), "Symmetric coupling matrix");
    require(k[0][0] > 0.0 && k[1][1] > 0.0, "Positive diagonal");
    const double diagonal_product = k[0][0] * k[1][1];
    const double off_diagonal_product = k[0][1] * k[1][0];
    require(diagonal_product >= off_diagonal_product || near(diagonal_product, off_diagonal_product),
            "Positive-semidefinite coupling matrix");
    return system;
}

bool complementary(const System& system, Pair lambda) {
    const Pair w = final_speed(system, lambda);
    for (int i = 0; i < 2; ++i) {
        if (!(lambda[i] >= -fixture_tolerance && w[i] >= -fixture_tolerance &&
              std::abs(lambda[i] * w[i]) <= fixture_tolerance)) {
            return false;
        }
    }
    return true;
}

// Enumerate the four active sets; singular 'both active' systems are not inverted.
std::optional<Pair> active_set_reference(const System& system) {
    const auto& k = system.k;
    for (int mask = 0; mask < 4; ++mask) {
        Pair lambda{};
        if (mask == 1) {
            lambda[0] = -system.u[0] / k[0][0];
        } else if (mask == 2) {
            lambda[1] = -system.u[1] / k[1][1];
        } else if (mask == 3) {
            const double determinant = k[0][0] * k[1][1] - k[0][1] * k[1][0];
            const double arithmetic_scale = std::abs(k[0][0] * k[1][1]) +
                                            std::abs(k[0][1] * k[1][0]);
            if (determinant <= 64.0 * std::numeric_limits<double>::epsilon() * arithmetic_scale) {
                continue;
            }
            lambda[0] = (-k[1][1] * system.u[0] + k[0][1] * system.u[1]) / determinant;
            lambda[1] = (k[1][0] * system.u[0] - k[0][0] * system.u[1]) / determinant;
        }
        if (complementary(system, lambda)) {
            return lambda;
        }
    }
    return std::nullopt;
}

struct Iterated {
    Pair lambda{};
    double minimum_increment = 0.0;
};

// Projected Gauss-Seidel with accumulated nonnegative impulse. Local to test.
Iterated projected_iterations(const System& system, bool reverse = false) {
    Iterated result;
    constexpr int sweeps = 80;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int ordinal = 0; ordinal < 2; ++ordinal) {
            const int i = reverse ? 1 - ordinal : ordinal;
            const Pair w = final_speed(system, result.lambda);
            const double updated = std::max(0.0, result.lambda[i] - w[i] / system.k[i][i]);
            const double delta = updated - result.lambda[i];
            result.minimum_increment = std::min(result.minimum_increment, delta);
            result.lambda[i] = updated;
        }
    }
    return result;
}

void apply_coupled_impulses(RigidBody& a, RigidBody& b, const System& system, Pair lambda) {
    for (int i = 0; i < 2; ++i) {
        const Vec3 impulse = lambda[i] * system.normal;
        if (!a.mass_properties.is_static()) {
            a.linear_velocity = a.linear_velocity - a.mass_properties.inverse_mass() * impulse;
            a.angular_velocity = a.angular_velocity -
                physics::dynamics::world_inverse_inertia(a) * cross(system.arm_a[i], impulse);
        }
        if (!b.mass_properties.is_static()) {
            b.linear_velocity = b.linear_velocity + b.mass_properties.inverse_mass() * impulse;
            b.angular_velocity = b.angular_velocity +
                physics::dynamics::world_inverse_inertia(b) * cross(system.arm_b[i], impulse);
        }
    }
}

double kinetic_energy(const RigidBody& body) {
    if (body.mass_properties.is_static()) return 0.0;
    return 0.5 * (body.mass_properties.mass() * dot(body.linear_velocity, body.linear_velocity) +
        dot(body.angular_velocity, physics::dynamics::world_inertia(body) * body.angular_velocity));
}

Vec3 linear_momentum(const RigidBody& body) {
    return body.mass_properties.is_static() ? Vec3{} : body.mass_properties.mass() * body.linear_velocity;
}

Vec3 angular_momentum(const RigidBody& body) {
    return body.mass_properties.is_static() ? Vec3{} :
        cross(body.position, linear_momentum(body)) +
        physics::dynamics::world_inertia(body) * body.angular_velocity;
}

double predicted_energy_change(const System& system, Pair lambda) {
    return system.u[0] * lambda[0] + system.u[1] * lambda[1] +
        0.5 * (lambda[0] * (system.k[0][0] * lambda[0] + system.k[0][1] * lambda[1]) +
               lambda[1] * (system.k[1][0] * lambda[0] + system.k[1][1] * lambda[1]));
}

struct Fixture {
    RigidBody a;
    RigidBody b;
    Contacts contacts;
};

Fixture boxes(bool static_ground, double u1, double u2) {
    constexpr double half = 0.5;
    const double h = 1.0 / std::sqrt(6.0);
    Fixture fixture;
    fixture.a.position = static_ground ? Vec3{0, -half, 0} : Vec3{};
    fixture.b.position = static_ground ? Vec3{0, half, 0} : Vec3{0, 1, 0};
    fixture.b.mass_properties = *MassProperties::box(1.0, {1, 1, 1});
    if (!static_ground) {
        fixture.a.mass_properties = *MassProperties::box(1.0, {1, 1, 1});
    } else {
        fixture.a.linear_velocity = {123, 456, 789}; // Ignored static stored velocity.
    }
    fixture.b.linear_velocity = {0, (u1 + u2) * 0.5, 0};
    const double omega = (u1 - u2) / (2.0 * h);
    fixture.b.angular_velocity = {omega, 0, omega};
    fixture.contacts = {{
        ContactGeometry{{0, 1, 0}, ContactPoint{{h, half, 0}, {h, -half, 0}, 0}},
        ContactGeometry{{0, 1, 0}, ContactPoint{{0, half, h}, {0, -half, h}, 0}}
    }};
    return fixture;
}

void check_physics(Fixture fixture, Pair impulse) {
    const System system = make_system(fixture.a, fixture.b, fixture.contacts);
    const double energy_before = kinetic_energy(fixture.a) + kinetic_energy(fixture.b);
    const Vec3 momentum_before = linear_momentum(fixture.a) + linear_momentum(fixture.b);
    const Vec3 angular_before = angular_momentum(fixture.a) + angular_momentum(fixture.b);
    const RigidBody before_a = fixture.a;
    const RigidBody before_b = fixture.b;
    apply_coupled_impulses(fixture.a, fixture.b, system, impulse);
    const double energy_after = kinetic_energy(fixture.a) + kinetic_energy(fixture.b);
    require(near(energy_after - energy_before, predicted_energy_change(system, impulse)),
            "Energy change matches the independent rigid-body state update");
    const Pair w = final_speed(system, impulse);
    const double quadratic = impulse[0] * (system.k[0][0] * impulse[0] + system.k[0][1] * impulse[1]) +
                             impulse[1] * (system.k[1][0] * impulse[0] + system.k[1][1] * impulse[1]);
    require(complementary(system, impulse) &&
            near(energy_after - energy_before, -0.5 * quadratic),
            "Complementary impulses dissipate exactly half lambda-transpose K lambda");
    require(energy_after <= energy_before || near(energy_after, energy_before), "No energy creation");
    require(near(fixture.a.position, before_a.position) && near(fixture.b.position, before_b.position),
            "Positions unchanged by impulses");
    require(near(fixture.a.orientation.w, before_a.orientation.w) &&
            near(fixture.b.orientation.w, before_b.orientation.w), "Orientations unchanged");
    if (!fixture.a.mass_properties.is_static() && !fixture.b.mass_properties.is_static()) {
        require(near(linear_momentum(fixture.a) + linear_momentum(fixture.b), momentum_before),
                "Total linear momentum conserved");
        require(near(angular_momentum(fixture.a) + angular_momentum(fixture.b), angular_before),
                "Total angular momentum conserved");
    } else {
        require(near(fixture.a.linear_velocity, before_a.linear_velocity),
                "Static body stored velocity remains untouched");
    }
    const System after = make_system(fixture.a, fixture.b, fixture.contacts);
    require(near(after.u[0], w[0]) && near(after.u[1], w[1]),
            "Predicted and observed post-impulse normal speeds match");
}

void basic_examples() {
    {
        Fixture example = boxes(true, -1.0, -1.0);
        const System system = make_system(example.a, example.b, example.contacts);
        require(near(system.k[0][0], 2) && near(system.k[1][1], 2) &&
                near(system.k[0][1], 1) && near(system.k[1][0], 1), "Physical K = [[2,1],[1,2]]");
        require(near(system.u[0], -1.0) && near(system.u[1], -1.0), "Both initial speeds are -1");
        require(!complementary(system, {std::numeric_limits<double>::quiet_NaN(), 0.0}),
                "Nonfinite candidates cannot satisfy complementarity");
        const auto reference = active_set_reference(system);
        require(reference.has_value(), "Both-active reference exists");
        require(near((*reference)[0], 1.0 / 3.0) && near((*reference)[1], 1.0 / 3.0),
                "Both contacts active, each impulse 1/3");
        const auto pgs = projected_iterations(system);
        const auto reversed = projected_iterations(system, true);
        require(complementary(system, pgs.lambda) && complementary(system, reversed.lambda) &&
                near(pgs.lambda[0], (*reference)[0]) && near(pgs.lambda[1], (*reference)[1]) &&
                near(reversed.lambda[0], (*reference)[0]) && near(reversed.lambda[1], (*reference)[1]),
                "Both iteration orders agree with the reference solution");
        check_physics(example, *reference);
        std::cout << "both active: lambda=(" << (*reference)[0] << ", " << (*reference)[1] << ")\n";
    }
    {
        Fixture example = boxes(true, -0.2, -1.0);
        const System system = make_system(example.a, example.b, example.contacts);
        require(near(system.u[0], -0.2) && near(system.u[1], -1.0), "Both points initially close");
        const auto reference = active_set_reference(system);
        require(reference.has_value(), "Single-active reference exists");
        require(near((*reference)[0], 0.0) && near((*reference)[1], 0.5),
                "Point 1 inactive, point 2 impulse 1/2");
        const auto pgs = projected_iterations(system);
        require(near(pgs.minimum_increment, -0.1), "Iterations must retract the initial 0.1 impulse");
        const auto reversed = projected_iterations(system, true);
        require(complementary(system, pgs.lambda) && complementary(system, reversed.lambda) &&
                near(pgs.lambda[0], 0.0) && near(pgs.lambda[1], 0.5) &&
                near(reversed.lambda[0], 0.0) && near(reversed.lambda[1], 0.5),
                "Both iteration orders converge to one active point");
        require(near(final_speed(system, *reference)[0], 0.3) &&
                near(final_speed(system, *reference)[1], 0.0), "Inactive point separates");
        check_physics(example, *reference);
        std::cout << "point 1 inactive: lambda=(" << (*reference)[0] << ", "
                  << (*reference)[1] << "), minimum increment=" << pgs.minimum_increment << '\n';
    }
    {
        Fixture example = boxes(true, 0.5, 0.5);
        const System system = make_system(example.a, example.b, example.contacts);
        require(near(system.u[0], 0.5) && near(system.u[1], 0.5), "Both points initially separate");
        const auto reference = active_set_reference(system);
        require(reference.has_value() && (*reference)[0] == 0.0 && (*reference)[1] == 0.0,
                "No impulse for separating contacts");
    }
    {
        Fixture example = boxes(false, -1.0, -1.0);
        const System system = make_system(example.a, example.b, example.contacts);
        require(near(system.k[0][0], 4) && near(system.k[0][1], 2) &&
                near(system.k[1][0], 2) && near(system.k[1][1], 4),
                "Two dynamic boxes: K = [[4,2],[2,4]]");
        const auto reference = active_set_reference(system);
        require(reference.has_value() && near((*reference)[0], 1.0 / 6.0) &&
                near((*reference)[1], 1.0 / 6.0), "Two-dynamic-body exact solution");
        check_physics(example, *reference);
    }
    {
        Fixture original = boxes(false, -0.2, -1.0);
        original.a.mass_properties = *MassProperties::box(1.5, {1, 1, 1.5});
        original.b.mass_properties = *MassProperties::box(0.75, {2, 1, 1});
        const System before = make_system(original.a, original.b, original.contacts);
        Fixture transformed = original;
        const auto q = physics::math::from_axis_angle({1, 2, 3}, 0.7);
        require(q.has_value(), "Rigid-transform test rotation exists");
        const Vec3 offset{100, -70, 110};
        for (RigidBody* body : {&transformed.a, &transformed.b}) {
            body->position = rotate(*q, body->position) + offset;
            body->orientation = *q * body->orientation;
            body->linear_velocity = rotate(*q, body->linear_velocity);
            body->angular_velocity = rotate(*q, body->angular_velocity);
        }
        const System after = make_system(transformed.a, transformed.b, transformed.contacts);
        for (int i = 0; i < 2; ++i) {
            require(near(after.u[i], before.u[i]), "Common rigid transform preserves normal speeds");
            for (int j = 0; j < 2; ++j) {
                require(near(after.k[i][j], before.k[i][j]),
                        "Common rigid transform preserves coupling matrix");
            }
        }
        const auto reference = active_set_reference(after);
        require(reference.has_value() && complementary(after, *reference),
                "Rotated/transformed two-contact solve succeeds");
        const auto original_reference = active_set_reference(before);
        require(original_reference && near((*original_reference)[0], (*reference)[0]) &&
                near((*original_reference)[1], (*reference)[1]), "Common transform preserves the impulse solution");
        check_physics(transformed, *reference);
    }
    {
        Fixture example = boxes(true, -1.0, -1.0);
        example.contacts[1] = example.contacts[0]; // Identical constraints: rank deficient.
        const System system = make_system(example.a, example.b, example.contacts);
        require(near(system.k[0][0], 2) && near(system.k[0][1], 2) &&
                near(system.k[1][0], 2) && near(system.k[1][1], 2),
                "Duplicate contacts create a singular matrix");
        const auto reference = active_set_reference(system);
        const auto pgs = projected_iterations(system);
        const auto reversed = projected_iterations(system, true);
        require(reference.has_value() && complementary(system, *reference) &&
                complementary(system, pgs.lambda) && complementary(system, reversed.lambda),
                "Singular system handled without inversion");
        require(near((*reference)[0] + (*reference)[1], 0.5) &&
                near(pgs.lambda[0] + pgs.lambda[1], 0.5) &&
                near(reversed.lambda[0] + reversed.lambda[1], 0.5) &&
                !near(pgs.lambda[0], reversed.lambda[0]),
                "Duplicate impulses may be distributed nonuniquely");
        check_physics(example, *reference);
        std::cout << "duplicate contacts: total impulse=" << pgs.lambda[0] + pgs.lambda[1]
                  << " in either order, different splits\n";
    }
}

} // namespace

int main() {
    basic_examples();
    std::cout << "two_contact_experiment: " << checks << " checks passed\n";
}
