# Buro Engine

Buro Engine is a C++20 library for convex collision queries and rigid-body simulation with frictional contact.

## Build and test

Run these commands from the engine directory with CMake 3.20 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --no-tests=error --output-on-failure
```

With MinGW, put the runtime DLLs on `PATH` or configure with `-DCMAKE_EXE_LINKER_FLAGS=-static`.

[Contact manifolds](tests/contact_manifold_tests.cpp) | [Frictional impulses](tests/manifold_impulse_tests.cpp) | [World stepping](tests/physics_world_tests.cpp) | [Stability](tests/physics_world_stability_tests.cpp)

## Drop a sphere onto a floor

Place `drop.cpp` and the following `CMakeLists.txt` in a new project directory.
Put the engine sources in its `BuroEngine/` subdirectory.

```cmake
cmake_minimum_required(VERSION 3.20)
project(Drop LANGUAGES CXX)

add_subdirectory(BuroEngine)
add_executable(drop drop.cpp)
target_link_libraries(drop PRIVATE physics_world)
```

In `drop.cpp`, the sphere starts at `y = 2` and the static floor ends at `y = 0`.
After two simulated seconds, `drop` prints the sphere's center height and
vertical velocity. Expect about `0.5` and `0`, allowing for a small penetration
tolerance.

```cpp
#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/vec3.h"
#include "physics/world/physics_world.h"

#include <iostream>

int main() {
    using physics::dynamics::RigidBody;
    namespace geo = physics::geometry;

    const physics::math::Vec3 gravity{0.0, -9.81, 0.0};
    physics::world::PhysicsWorld world(gravity);
    RigidBody floor{};
    floor.position = {0.0, -0.5, 0.0};
    world.add_body({floor, geo::Box({3.0, 0.5, 3.0})});

    constexpr double radius = 0.5;
    RigidBody ball{};
    ball.position = {0.0, 2.0, 0.0};
    ball.mass_properties = physics::dynamics::MassProperties::sphere(1.0, radius).value();
    const auto id = world.add_body({ball, geo::Sphere(radius)});

    for (int i = 0; i < 240; ++i) {
        const auto result = world.step(1.0 / 120.0);
        if (result.status != physics::world::WorldStepStatus::Stepped) {
            std::cerr << "Step failed at tick " << i + 1 << '\n';
            return 1;
        }
    }
    const auto& state = world.body(id).body;
    std::cout << state.position.y << ' ' << state.linear_velocity.y << '\n';
}
```

## Read the step result

[`PhysicsWorld::step`](include/physics/world/physics_world.h) updates trial velocities
from gravity and loads, then solves contacts at the starting poses. It advances
the poses and corrects penetration using fresh geometry. A contact formed during
motion can receive position correction immediately and velocity response on the
next step. Its normal velocity may still be closing.

| Status | Meaning |
| --- | --- |
| `Stepped` | Dynamic poses and velocities are committed and dynamic loads cleared. |
| `InvalidInput` | Check the timestep, body state, loads and solver options. |
| `UnsupportedPair` | A pair involving a dynamic body includes a capsule. |
| `IndeterminateGeometry` | Contact geometry is ambiguous at the available precision. |
| `NoConvergence` | The solver could not meet its criteria within the iteration or pass budget. |
| `NumericalFailure` | Arithmetic or coordinate precision prevented a reliable result. |

- Every failure leaves all bodies byte-for-byte unchanged, including pending loads.
- Static bodies remain unchanged. The world skips static-static pairs.
- Restitution is zero. Set both bodies' friction coefficients above zero for frictional sliding.
- Discrete steps can miss fast crossings. A successful step allows penetration within `slop`, solver tolerance and coordinate uncertainty.

## Choose a lower-level API

| Task | Entry point | Scope |
| --- | --- | --- |
| Integrate a free body | [Rigid-body dynamics](include/physics/dynamics/rigid_body.h) | World-space velocities, forces and torques |
| Measure a gap | [GJK distance](include/physics/geometry/gjk.h) | Spheres, boxes and capsules |
| Estimate penetration | [EPA](include/physics/geometry/epa.h) | The same shapes, with approximate witnesses |
| Find surface anchors | [Contact geometry](include/physics/geometry/contact.h) | Sphere pairs and sphere-box pairs. Manifolds also support box-box. |
| Resolve velocity | [Normal impulse](include/physics/response/normal_impulse.h) or [Coulomb impulses](include/physics/response/manifold_impulse.h) | One normal contact or a manifold of up to four contacts |
| Correct poses | [Manifold position correction](include/physics/response/manifold_position.h) | Saved anchors and a fixed entry normal. Velocities stay unchanged. |

- [Shapes](include/physics/geometry/shapes.h) use box **half-extents**. [Box inertia](include/physics/dynamics/mass_properties.h) takes **full side lengths**. Capsule half-length excludes both caps along local Y.
- Use right-handed Y-up coordinates, radians and unit quaternions. [`relative_transform`](include/physics/math/transform.h) maps B into A.
- GJK and EPA return witnesses and normals in A's frame. Each contact anchor uses its own body's local frame. The manifold normal is A-local.
- A zero GJK distance gives no penetration depth. For EPA, use `normal_separation_upper_bound` for motion along the returned normal. The global upper bound may apply to another direction.

<details>
<summary>Effective accuracy and scale limits</summary>

Let `S` be the maximum of both shape extents and the largest absolute component
of `b_to_a.translation`. Each extent is the sphere radius, largest box half-extent
or capsule radius plus half-length.

With `ε` equal to machine epsilon for `double`, the roundoff allowance
`E = 256 * ε * S` must be positive and representable. Extreme scales can cause
underflow or overflow even for finite inputs.

The [GJK implementation](src/geometry/gjk.cpp) uses the tolerances in `GJKOptions`.
For `Separated`, `distance` must be positive and both inequalities must hold.

```text
P = absolute_proximity_tolerance + relative_proximity_tolerance * S
lower_bound > P
upper_bound - lower_bound <= absolute_distance_tolerance
                            + relative_distance_tolerance * upper_bound + 4 * E
```

</details>
