# Buro Engine

Buro Engine is a C++20 library for convex collision queries, rigid-body simulation, tetrahedral FEM soft bodies and frictional rigid-soft pair coupling. Multi-rigid soft-body networks and the OpenGL viewer are not part of this snapshot.

## Build and test

Run these commands from the engine directory with CMake 3.20 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --no-tests=error --output-on-failure
```

With MinGW, put the runtime DLLs on `PATH` or configure with `-DCMAKE_EXE_LINKER_FLAGS=-static`.

[Pair-coupler tests](tests/rigid_soft_coupler_tests.cpp) | [Pair-coupler stability](tests/rigid_soft_coupler_stability_tests.cpp) | [Soft-body tests](tests/soft_body_tests.cpp) | [Soft-body stability](tests/soft_body_stability_tests.cpp) | [World stepping](tests/physics_world_tests.cpp) | [World stability](tests/physics_world_stability_tests.cpp) | [Contact manifolds](tests/contact_manifold_tests.cpp)

## Drop a rigid sphere onto a soft pad

Place `couple.cpp` and the following `CMakeLists.txt` in a new project directory.
Put the engine sources in its `BuroEngine/` subdirectory.

```cmake
cmake_minimum_required(VERSION 3.20)
project(Couple LANGUAGES CXX)

add_subdirectory(BuroEngine)
add_executable(couple couple.cpp)
target_link_libraries(couple PRIVATE physics_coupling)
```

In `couple.cpp`, a 2 kg, 0.2 m sphere drops from `y = 0.85` onto a bottom-pinned `1 m by 0.5 m by 1 m` soft pad (`y = 0` to `0.5`), applying the sphere's weight each tick with `apply_force`.
After three simulated seconds, `couple` prints the sphere's center height and vertical velocity. Expect about `0.677` (compressed below the `0.7` rest contact height) and a velocity near `0`.

```cpp
#include "physics/coupling/rigid_soft_coupler.h"
#include "physics/dynamics/mass_properties.h"
#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <array>
#include <iostream>

int main() {
    using physics::math::Vec3;
    namespace cp = physics::coupling;
    namespace dyn = physics::dynamics;
    namespace geo = physics::geometry;
    namespace sb = physics::softbody;

    const std::array<Vec3, 8> rest{{
        {-0.5, 0.0, -0.5}, { 0.5, 0.0, -0.5}, { 0.5, 0.0,  0.5}, {-0.5, 0.0,  0.5},
        {-0.5, 0.5, -0.5}, { 0.5, 0.5, -0.5}, { 0.5, 0.5,  0.5}, {-0.5, 0.5,  0.5},
    }};
    const std::array<sb::TetrahedronIndices, 5> tets{{
        {0, 2, 1, 5}, {0, 3, 2, 7}, {0, 7, 5, 4}, {2, 5, 7, 6}, {0, 2, 5, 7},
    }};
    const std::array<bool, 8> pinned{{true, true, true, true, false, false, false, false}};
    auto soft_res = sb::create_soft_body(rest, tets, {5e4, 0.3, 1000.0}, pinned);
    if (soft_res.status != sb::SoftBodyCreateStatus::Created) {
        return 1;
    }
    sb::SoftBody& pad = *soft_res.body;
    pad.set_gravity({0.0, -9.81, 0.0});

    auto coupler_res = cp::create_rigid_soft_coupler(pad);
    if (coupler_res.status != cp::RigidSoftCouplerCreateStatus::Created) {
        return 1;
    }
    cp::RigidSoftCoupler& coupler = *coupler_res.coupler;

    constexpr double radius = 0.2, mass = 2.0;
    const geo::ConvexShape shape = geo::Sphere(radius);
    dyn::RigidBody ball{};
    ball.position = {0.0, 0.85, 0.0};
    ball.mass_properties = dyn::MassProperties::sphere(mass, radius).value();

    for (int i = 0; i < 360; ++i) {
        dyn::apply_force(ball, {0.0, -9.81 * mass, 0.0});
        const auto step = coupler.step(pad, ball, shape, 0.5, 1.0 / 120.0);
        if (step.status != cp::RigidSoftStepStatus::Stepped) {
            std::cerr << "Step failed at tick " << i + 1 << '\n';
            return 1;
        }
    }
    std::cout << ball.position.y << ' ' << ball.linear_velocity.y << '\n';
}
```

## Couple a soft body and a rigid body

[`create_rigid_soft_coupler`](include/physics/coupling/rigid_soft_coupler.h) snapshots the soft body's reference mesh, material, masses and pins and preallocates independent solver scratch. [`RigidSoftCoupler::step`](include/physics/coupling/rigid_soft_coupler.h) solves one coupled Backward Euler step ([`rigid_soft_coupler.cpp`](src/coupling/rigid_soft_coupler.cpp), [`coupling_kernel.h`](src/coupling/coupling_kernel.h), [`fem_kernel.h`](src/softbody/fem_kernel.h)) for the `SoftBody` and one `Sphere` or `Box` `RigidBody`.

| `RigidSoftCouplerCreateStatus` | Meaning |
| --- | --- |
| `Created` | `coupler` is ready (copyable and movable, with independent scratch per copy). Non-2-manifold exterior edges still allow `Sphere` contacts while disabling `Box`. |
| `InvalidMesh` | Empty mesh, invalid reference data, degenerate rest element or no exterior boundary. |
| `NonconformingMesh` | An interior face is shared by more than two tetrahedra or has inconsistent orientation. |
| `NumericalFailure` | Conditioning, scale or allocation failure while preparing workspace. |

| `RigidSoftStepStatus` | Meaning |
| --- | --- |
| `Stepped` | Nodal force balance, discrete rigid torque balance and contact gaps are certified, states are committed and pending loads are cleared. |
| `InvalidInput` | Check that `soft` matches the coupler's mesh, and check `dt`, friction, options, body states, loads, quaternions and stationary pins. |
| `UnsupportedConfiguration` | `soft` has registered planes, `rigid_shape` is a `Capsule`, or `rigid_shape` is a `Box` on a non-2-manifold boundary mesh. |
| `IndeterminateGeometry` | Deformed geometry is inverted, enclosed or has an ambiguous contact normal. |
| `NoConvergence` | The solver ran out of geometry refreshes, contact passes or inner Newton-CG iterations. |
| `NumericalFailure` | Arithmetic overflowed or coordinate precision could not resolve the requested tolerances. |

- `step()` performs zero heap allocations, even after copy or move. Every failure leaves `soft` and `rigid` byte-for-byte unchanged, including pending loads.
- `soft.gravity()` persists across steps, while `soft.forces()` and `rigid` forces and torques are consumed on `Stepped`. Apply rigid weight each step with [`apply_force`](include/physics/dynamics/rigid_body.h).
- On `Stepped`, a static `RigidBody` keeps its pose and clears its stored velocities and loads, matching [`dynamics::integrate`](include/physics/dynamics/rigid_body.h).
- Registered `SoftBodyPlane`s are rejected by `RigidSoftCoupler::step`.
- Backward Euler provides the only damping, smoothed friction creeps slowly under sustained tangential load, and discrete steps can miss fast crossings. `Capsule` coupling, multi-rigid networks, CCD and self-collision are excluded.

<details>
<summary>RigidSoftStepOptions defaults</summary>

| `RigidSoftStepOptions` field | Default | Meaning |
| --- | --- | --- |
| `absolute_force_tolerance`, `relative_force_tolerance` | `1e-8`, `1e-7` | Force and scaled-torque balance tolerances |
| `gap_tolerance` | `1e-6` | Allowed contact penetration [m] |
| `friction_smoothing_velocity` | `1e-3` | Tangential friction smoothing speed [m/s] |
| `max_geometry_passes`, `max_contact_passes` | `8`, `32` | Contact-frame refresh and AL pass limits |
| `max_outer_iterations`, `max_cg_iterations` | `64`, `256` | Newton and inner CG limits per pass |
| `max_line_search_trials` | `24` | Backtracking trials per Newton step |

</details>

## Targets and lower-level APIs

| [CMake target](CMakeLists.txt) | Headers | Scope |
| --- | --- | --- |
| `physics_coupling` | [`rigid_soft_coupler.h`](include/physics/coupling/rigid_soft_coupler.h) | Coupled stepping for one `SoftBody` and one `Sphere` or `Box` |
| `physics_softbody` | [`soft_body.h`](include/physics/softbody/soft_body.h) | Standalone tetrahedral FEM, stationary pins and frictional planes |
| `physics_world` | [`physics_world.h`](include/physics/world/physics_world.h) | Standalone discrete multi-body rigid stepping for spheres and boxes |
| `physics_response` | [`normal_impulse.h`](include/physics/response/normal_impulse.h), [`manifold_impulse.h`](include/physics/response/manifold_impulse.h), [`manifold_position.h`](include/physics/response/manifold_position.h) | Single normal impulse, 1 to 4 point Coulomb impulses ([`coulomb_block.h`](src/response/coulomb_block.h)) and pose correction |
| `physics_geometry` | [`shapes.h`](include/physics/geometry/shapes.h), [`support.h`](include/physics/geometry/support.h), [`gjk.h`](include/physics/geometry/gjk.h), [`epa.h`](include/physics/geometry/epa.h), [`contact.h`](include/physics/geometry/contact.h) | Spheres, boxes and capsules, support queries, GJK, EPA and contact manifolds ([`box_box_manifold.cpp`](src/geometry/box_box_manifold.cpp)) |
| `physics_dynamics` | [`mass_properties.h`](include/physics/dynamics/mass_properties.h), [`rigid_body.h`](include/physics/dynamics/rigid_body.h) | Sphere and box inertia (`mass == 0` is static), world-space loads and free-body integration |
| `physics_math` | [`vec3.h`](include/physics/math/vec3.h), [`mat3.h`](include/physics/math/mat3.h), [`quat.h`](include/physics/math/quat.h), [`transform.h`](include/physics/math/transform.h) | Header-only `double` vectors, row-major `Mat3`, quaternions and rigid transforms |

- [Shapes](include/physics/geometry/shapes.h) use box **half-extents**. [Box inertia](include/physics/dynamics/mass_properties.h) takes **full side lengths**. Capsule `half_length` excludes both caps along local Y.
- Use finite `double` values, right-handed Y-up coordinates, column vectors, radians and unit Hamilton quaternions `(w, x, y, z)` (`a * b` applies `b` first).
- [`relative_transform(world_from_a, world_from_b)`](include/physics/math/transform.h) maps B into A. GJK, EPA and rigid manifold normals use A's frame; each rigid contact anchor uses its own body's local frame.
- Standalone [`SoftBody::step`](include/physics/softbody/soft_body.h) and [`PhysicsWorld::step`](include/physics/world/physics_world.h) also perform zero heap allocations during `step()` and roll back all state on failure.

<details>
<summary>Mesh conditioning and GJK/EPA bounds</summary>

With `ε` equal to machine epsilon for `double`, `r = 64 * ε`, longest rest edge `L` and rest edge matrix `Dm`, [`create_soft_body`](include/physics/softbody/soft_body.h) requires `det(Dm / L) > r`, Frobenius condition number `||Dm||_F * ||Dm^-1||_F < 2^23` and Poisson ratio bounded away from `-1` and `0.5`.

Only `GJKStatus::Separated` ([`gjk.h`](include/physics/geometry/gjk.h), [`gjk.cpp`](src/geometry/gjk.cpp)) supplies a normal from A to B; `WithinTolerance` reports `distance == 0` and can mean a small gap, touching or overlap. [`epa_penetration`](include/physics/geometry/epa.h) ([`epa.cpp`](src/geometry/epa.cpp)) populates approximate witnesses only on `Penetrating`; use `normal_separation_upper_bound` for motion along `geometry->normal`.

</details>
