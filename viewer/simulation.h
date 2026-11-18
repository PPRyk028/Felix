#pragma once

#include "physics/dynamics/rigid_body.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

namespace viewer {

inline constexpr double fixed_dt = 1.0 / 120.0;
inline constexpr double box_side = 1.0;
inline constexpr double sphere_radius = 0.65;

struct DemoBody {
    physics::dynamics::RigidBody body;
    physics::math::Transform previous_pose;
};

struct Demo {
    DemoBody box, sphere, capsule;
    double accumulator = 0.0;
};

Demo make_demo();

// On success previous_pose is the state immediately before this step.
[[nodiscard]] bool step_body(DemoBody& object, physics::math::Vec3 force);

// elapsed is finite and nonnegative. Returns the failed body's name or nullptr.
// A failure ends the demonstration; the caller must not render a partial step.
[[nodiscard]] const char* advance_frame(Demo& demo, double elapsed);

// alpha is in [0, 1]. Physics poses have finite positions and unit rotations.
physics::math::Transform render_pose(const DemoBody& object, double alpha);

} // namespace viewer
