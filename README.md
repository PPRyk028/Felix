# Buro Engine

A minimal C++20 foundation for a 3D physics engine. Currently implemented:
header-only `Vec3`, `Mat3`, `Quat`, rigid `Transform`, mass properties, and
independent rigid-body dynamics, with no dependencies. Collision detection,
constraint solvers, and soft-body simulation are outside the current scope.

## Build and test

Requires CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

With MinGW on Windows, make the compiler's runtime DLLs discoverable when running
tests, or add `-DCMAKE_EXE_LINKER_FLAGS=-static` at configuration time. The latter
was used for local verification with the portable LLVM-MinGW toolchain.

Link the `physics_math` interface target to use the headers and C++20 requirement.
The math APIs are in `physics::math`; include the relevant `physics/math/*.h` header.
Link `physics_dynamics` for the rigid-body APIs in `physics::dynamics` under
`physics/dynamics/`. Both `math_tests` and `rigid_body_tests` check failures without
`assert` and build with warnings treated as errors.

## Mathematical conventions

- Right-handed coordinates, Y-up, column vectors, radians, and `double` precision.
- Matrices store elements in row-major order; `m(row, column)` accesses an element.
  Storage order does not change the column-vector multiplication convention.
- Hamilton quaternions store `(w, x, y, z)` and describe active rotations.
  A positive quarter turn around +Y sends +X to -Z.
- `q1 * q2` applies `q2` first, then `q1`; transforms compose the same way.
- A transform maps local points to world points by `R * point + translation`.
  Directions receive rotation only. `inverse(t)` maps world back to local.
- Default vectors are zero; default matrices, quaternions, and transforms are
  identity. `Mat3::zero()` and `Mat3::diagonal(v)` are explicit alternatives.

## Contracts and numerical limits

`normalized(Vec3)` and `normalized(Quat)` return `std::nullopt` for zero or any
nonfinite component. They scale by the largest component before normalization,
so finite nonzero inputs can normalize even when their unscaled norm would
overflow or their squared norm would underflow. No arbitrary epsilon rejects
small, valid inputs. `length` and `norm` use `std::hypot` to avoid intermediate
overflow/underflow; the result can still exceed the range of `double`.

`from_axis_angle(axis, angle)` accepts any finite nonzero axis, normalizes it,
and returns an optional quaternion. It rejects nonfinite angles and invalid axes,
even for zero angle. Rotation, matrix conversion, and all transform operations
require unit quaternions. They neither validate nor normalize that invariant on
every operation. Quaternion products can drift from unit length; explicitly
normalize when needed after accumulated operations. `conjugate(q)` is the inverse
only for a unit quaternion.

Scalar division requires a nonzero divisor; matrix indices must be in `[0, 3)`.
Ordinary arithmetic expects finite inputs and representable intermediate results.
Dot/cross products, squared lengths/norms, matrix products, rotations, and
translations can overflow, underflow, or lose accuracy through cancellation at
extreme scales. Very large angles depend on the standard library's trigonometric
argument reduction. No general compensated arithmetic is provided.

The primitives use fixed-size storage and perform no heap allocation. Tests use
absolute tolerances in the quantity's units near zero and relative tolerances
at larger scales; no runtime tolerance framework is required.

## Rigid-body dynamics

The local origin is the center of mass and local axes are principal inertia axes.
Position denotes the world center of mass. Orientation is a unit, active,
local-to-world quaternion. Linear/angular velocities and applied forces/torques
are world-space. Callers must supply finite state and loads and normalize any
orientation they assign; established invariants are not revalidated per operation.

`MassProperties::sphere(mass, radius)` and `MassProperties::box(mass, full_sides)`
return `std::optional<MassProperties>`. Both require positive finite mass and
dimensions and reject unrepresentable moments or reciprocals. The shapes are
uniform solids: sphere moments are `2*m*r*r/5`; box moments are
`m*(b*b+c*c)/12`, cyclically, using full lengths. Lengths are weighted by the
square root of the mass factor before squaring to avoid unnecessary intermediate
overflow/underflow. Only mass and diagonal moments are stored. Inverses are
derived; no general matrix inverse or collision geometry is involved.

Default `MassProperties` and `RigidBody` values are static. Static mass `0` is a
marker for immobility, with zero inertia and inverse inertia, not a physical
zero-mass object. Assign validated mass properties to make a body dynamic:

```cpp
#include <physics/dynamics/mass_properties.h>
#include <physics/dynamics/rigid_body.h>

physics::dynamics::RigidBody body;
auto mass = physics::dynamics::MassProperties::sphere(2.0, 0.5);
if (!mass) { /* report invalid mass properties */ }
else {
    body.mass_properties = *mass;
    physics::dynamics::apply_force(body, {0.0, -19.62, 0.0});
    if (!physics::dynamics::integrate(body, 1.0 / 120.0)) {
        /* report failed step; body and loads are unchanged */
    }
}
```

`apply_force`, `apply_torque`, and `apply_force_at_point` accumulate world-space
loads. An off-center force adds `(point - position) cross force` to torque.
`clear_forces` clears both accumulators. Loads are consumed and cleared by every
successful step, including static steps; persistent forces must be reapplied.
Gravity is an ordinary external force supplied by the caller.

`world_inertia` and `world_inverse_inertia` compute `R * I_body * transpose(R)`
using the respective local diagonal. Accelerations are `force / mass` and
`I_world_inverse * (torque - omega cross (I_world * omega))`. The latter includes
the gyroscopic term for asymmetric bodies.

`integrate(body, dt)` requires a positive finite time step and returns `false`
for invalid time steps or nonfinite/degenerate computed results, without partial
state updates or lost loads. For a dynamic body it:

1. Evaluates linear and angular accelerations at the old state.
2. Advances both velocities by acceleration times `dt`.
3. Advances position with the updated linear velocity (semi-implicit Euler).
4. Forms a quaternion exponential increment from the updated world angular
   velocity times `dt`, left-multiplies orientation, and normalizes once.

Zero angular increments use identity directly, without normalizing a zero axis.
Static steps preserve position/orientation and set both velocities to zero.
The integrator uses fixed-size temporaries and performs no heap allocation.

This is a first-order method with explicit angular acceleration, not a fully
symplectic method or an energy-conserving integrator. Large time steps or strong
gyroscopic motion can be unstable; finite but inaccurate results are not
automatically rejected. Choose a sufficiently small step and assess convergence.
Arithmetic still requires representable intermediates; cancellation, subnormal
rounding, and very large trigonometric arguments limit accuracy. No arbitrary
damping, epsilon cutoff, adaptive stepping, or general force framework is used.

Tests cover analytical mass properties, invalid inputs, linear and angular motion,
static bodies, transformed inertia, force/torque accumulation, and atomic step
failure. A torque-free asymmetric-body test measures maximum relative angular
momentum and energy drift over one second at 200, 400, and 800 steps, checking
approximate conservation and decreasing error under time-step refinement.
