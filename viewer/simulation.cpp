#include "simulation.h"

#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <cmath>

namespace viewer {
namespace {

using physics::dynamics::MassProperties;
using physics::dynamics::RigidBody;
using physics::math::Quat;
using physics::math::Transform;
using physics::math::Vec3;

constexpr Vec3 box_anchor{-1.8, 0.0, 0.0};
constexpr Vec3 sphere_anchor{};
constexpr double stiffness = 3.0;
constexpr double damping = 0.15;

Transform pose(const RigidBody& body) {
    return {body.position, body.orientation};
}

Vec3 spring_force(const RigidBody& body, Vec3 anchor) {
    return -stiffness * (body.position - anchor) - damping * body.linear_velocity;
}

Quat slerp(Quat previous, Quat current, double alpha) {
    const double alignment = previous.w * current.w + previous.x * current.x +
                             previous.y * current.y + previous.z * current.z;
    if (alignment < 0.0) {
        current = {-current.w, -current.x, -current.y, -current.z};
    }
    const double cosine = std::min(std::abs(alignment), 1.0);
    double previous_weight = 1.0 - alpha;
    double current_weight = alpha;
    // Near alignment, normalized lerp handles roundoff above 1 and avoids a tiny
    // sine divisor. The spherical branch only passes values in [0, 0.9995) to acos.
    if (cosine < 0.9995) {
        const double angle = std::acos(cosine);
        const double sine = std::sin(angle);
        previous_weight = std::sin(previous_weight * angle) / sine;
        current_weight = std::sin(current_weight * angle) / sine;
    }
    // The weights are nonnegative and the sign-adjusted inputs cannot cancel.
    return *normalized(Quat{previous_weight * previous.w + current_weight * current.w,
                            previous_weight * previous.x + current_weight * current.x,
                            previous_weight * previous.y + current_weight * current.y,
                            previous_weight * previous.z + current_weight * current.z});
}

} // namespace

Demo make_demo() {
    const RigidBody box{
        .position = box_anchor + Vec3{0.0, 0.2, 0.0},
        .angular_velocity = {0.0, 0.7, 0.0},
        .mass_properties = *MassProperties::box(1.5, {box_side, box_side, box_side})
    };
    const RigidBody sphere{
        .position = sphere_anchor + Vec3{0.2, 0.0, 0.0},
        .mass_properties = *MassProperties::sphere(1.0, sphere_radius)
    };
    const RigidBody capsule{.position = {1.8, 0.0, 0.0}};
    return {{box, pose(box)}, {sphere, pose(sphere)}, {capsule, pose(capsule)}};
}

bool step_body(DemoBody& object, Vec3 force) {
    const Transform previous = pose(object.body);
    apply_force(object.body, force);
    if (!integrate(object.body, fixed_dt)) {
        return false;
    }
    object.previous_pose = previous;
    return true;
}

const char* advance_frame(Demo& demo, double elapsed) {
    constexpr double max_frame_time = 0.15;
    constexpr int max_steps = 16;
    demo.accumulator += std::min(elapsed, max_frame_time);
    for (int step = 0; step < max_steps && demo.accumulator >= fixed_dt; ++step) {
        if (!step_body(demo.box, spring_force(demo.box.body, box_anchor))) {
            return "box";
        }
        if (!step_body(demo.sphere, spring_force(demo.sphere.body, sphere_anchor))) {
            return "sphere";
        }
        if (!step_body(demo.capsule, {})) {
            return "capsule";
        }
        demo.accumulator -= fixed_dt;
    }
    // Drop any whole steps beyond the budget, keeping only the interpolation remainder.
    if (demo.accumulator >= fixed_dt) {
        demo.accumulator = std::fmod(demo.accumulator, fixed_dt);
    }
    return nullptr;
}

Transform render_pose(const DemoBody& object, double alpha) {
    const Transform& previous = object.previous_pose;
    return {(1.0 - alpha) * previous.translation + alpha * object.body.position,
            slerp(previous.rotation, object.body.orientation, alpha)};
}

} // namespace viewer
