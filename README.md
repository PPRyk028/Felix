<p align="center">
  <img src="docs/images/buro-logo.png" alt="Buro Engine logo" width="155">
</p>

<h1 align="center">Buro Engine</h1>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat&logo=cplusplus&logoColor=white" alt="C++20" width="75" height="20" style="display: inline-block; height: 20px; width: auto; margin: 2px;">
  <img src="https://img.shields.io/badge/CMake-3.20%2B-064F8C?style=flat&logo=cmake&logoColor=white" alt="CMake 3.20+" width="107" height="20" style="display: inline-block; height: 20px; width: auto; margin: 2px;">
  <img src="https://img.shields.io/badge/precision-FP64-1f6feb?style=flat" alt="FP64" width="96" height="20" style="display: inline-block; height: 20px; width: auto; margin: 2px;">
  <img src="https://img.shields.io/badge/dependencies-zero-2ea043?style=flat" alt="Zero core dependencies" width="118" height="20" style="display: inline-block; height: 20px; width: auto; margin: 2px;">
  <img src="https://img.shields.io/badge/viewer-OpenGL_3.3-5586A4?style=flat&logo=opengl&logoColor=white" alt="OpenGL 3.3 Viewer" width="139" height="20" style="display: inline-block; height: 20px; width: auto; margin: 2px;">
</p>

<p align="center">
  C++20 3D physics library for convex collision queries, rigid bodies, tetrahedral FEM soft bodies and frictional rigid-soft coupling, with an optional OpenGL viewer.
</p>

[![F6 sphere above a seesaw beam resting on two soft-body supports](docs/images/elastic-seesaw.png)](#optional-opengl-viewer)

## Build and test

Run these commands from the engine directory with CMake 3.20 or newer. The physics libraries have no external dependencies.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --no-tests=error --output-on-failure
```

With MinGW, put the runtime DLLs on `PATH` or configure with `-DCMAKE_EXE_LINKER_FLAGS=-static`.

[Network tests](tests/rigid_soft_network_tests.cpp) | [Network stability](tests/rigid_soft_network_stability_tests.cpp) | [Pair-coupler tests](tests/rigid_soft_coupler_tests.cpp) | [Soft-body tests](tests/soft_body_tests.cpp) | [World stepping](tests/physics_world_tests.cpp) | [Contact manifolds](tests/contact_manifold_tests.cpp) | [Viewer demo tests](viewer/demo_scenes_tests.cpp)

## Optional OpenGL viewer

| F5: Rigid-soft contact (wireframe) | F8: Tower impact (solid) |
| :---: | :---: |
| [![Wireframe sphere and box on a deformable cushion](docs/images/rigid-soft-stack.png)](docs/images/rigid-soft-stack.png) | [![A sphere toppling a tower of three boxes](docs/images/tower-impact.png)](docs/images/tower-impact.png) |

Pass `-DBURO_BUILD_VIEWER=ON` to build `buro_viewer`. An OpenGL 3.3 driver is required; CMake fetches GLFW 3.5.1 on first configure and builds vendored [GLAD](viewer/third_party/glad/README.md).

```sh
cmake -S . -B build-viewer -DBURO_BUILD_VIEWER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-viewer --config Release --target buro_viewer
./build-viewer/viewer/buro_viewer          # Visual Studio: .\build-viewer\viewer\Release\buro_viewer.exe
```

| Key | Scene ([`demo_scenes.cpp`](viewer/demo_scenes.cpp)) | Solver | What to watch |
| --- | --- | --- | --- |
| `F1` | Collision geometry | [`gjk_distance`](include/physics/geometry/gjk.h), [`epa_penetration`](include/physics/geometry/epa.h) | Box-sphere witnesses (`1` live, `2` separated, `3` overlapping, `J` and `L` move X) |
| `F2` | Box slide | [`PhysicsWorld`](include/physics/world/physics_world.h) | Falling box sliding to rest on a frictional platform |
| `F3` | FEM release | [`SoftBody`](include/physics/softbody/soft_body.h) | Bottom-pinned mesh recoiling from stretch and shear |
| `F4` | Ball on cushion | [`RigidSoftCoupler`](include/physics/coupling/rigid_soft_coupler.h) | Sphere compressing and rebounding off a soft cushion |
| `F5` | Ball on box on cushion | [`RigidSoftNetwork`](include/physics/coupling/rigid_soft_network.h) | Sphere landing on a dynamic box supported by the cushion |
| `F6` | Elastic seesaw | [`RigidSoftNetwork`](include/physics/coupling/rigid_soft_network.h) | Beam across two soft supports (`4`, `5` and `6` drop left, center or right) |
| `F7` | Table edge | [`RigidSoftNetwork`](include/physics/coupling/rigid_soft_network.h) | Sliding box knocking a ball across a pad and off the far edge |
| `F8` | Tower impact | [`PhysicsWorld`](include/physics/world/physics_world.h) | Heavy sphere toppling a three-box stack |
| `F9` | Elastic wave | [`SoftBody`](include/physics/softbody/soft_body.h) | Wave along a clamped beam, colored by height |

In [`viewer/main.cpp`](viewer/main.cpp), arrow keys orbit, `W` and `S` zoom, `Space` pauses, `N` advances one tick while paused, `R` resets the scene, `-` and `=` change playback speed, `G` switches between see-through wireframe and solid shading, and `Esc` quits.

## Stack a sphere and box on a soft pad

Place `network.cpp` and the following `CMakeLists.txt` in a new project directory.
Put the engine sources in its `BuroEngine/` subdirectory.

```cmake
cmake_minimum_required(VERSION 3.20)
project(NetworkStack LANGUAGES CXX)

add_subdirectory(BuroEngine)
add_executable(network_stack network.cpp)
target_link_libraries(network_stack PRIVATE physics_coupling)
```

In `network.cpp`, a rigid box and sphere drop onto a soft pad resting on the `y = 0` floor.
After three simulated seconds, `network_stack` prints the box height, sphere height and sphere vertical velocity. Expect about `0.584`, `0.864` and `0`.

```cpp
#include "physics/coupling/rigid_soft_network.h"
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
    auto soft_res = sb::create_soft_body(rest, tets, {6e4, 0.3, 1000.0});
    if (soft_res.status != sb::SoftBodyCreateStatus::Created) {
        return 1;
    }
    sb::SoftBody& pad = *soft_res.body;
    pad.set_gravity({0.0, -9.81, 0.0});
    if (!pad.add_plane({{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.6})) {
        return 1;
    }

    auto net_res = cp::create_rigid_soft_network(pad);
    if (net_res.status != cp::RigidSoftNetworkCreateStatus::Created) {
        return 1;
    }
    cp::RigidSoftNetwork& net = *net_res.network;
    net.set_rigid_gravity({0.0, -9.81, 0.0});
    if (!net.add_rigid_plane({{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.6})) {
        return 1;
    }

    dyn::RigidBody plate{};
    plate.position = {0.0, 0.65, 0.0};
    plate.mass_properties = dyn::MassProperties::box(1.5, {0.5, 0.2, 0.5}).value();
    const auto plate_id = net.add_rigid_body({plate, geo::Box({0.25, 0.1, 0.25}), 0.5, 0.5});

    constexpr double radius = 0.18;
    dyn::RigidBody ball{};
    ball.position = {0.0, 1.05, 0.0};
    ball.mass_properties = dyn::MassProperties::sphere(1.0, radius).value();
    const auto ball_id = net.add_rigid_body({ball, geo::Sphere(radius), 0.5, 0.5});
    if (!plate_id || !ball_id) {
        return 1;
    }

    for (int i = 0; i < 360; ++i) {
        const auto step = net.step(pad, 1.0 / 120.0);
        if (step.status != cp::RigidSoftStepStatus::Stepped) {
            std::cerr << "Step failed at tick " << i + 1 << '\n';
            return 1;
        }
    }
    std::cout << net.rigid_body(*plate_id).body.position.y << ' '
              << net.rigid_body(*ball_id).body.position.y << ' '
              << net.rigid_body(*ball_id).body.linear_velocity.y << '\n';
}
```

## Multi-body and pair rigid-soft coupling

Use [`RigidSoftCoupler`](include/physics/coupling/rigid_soft_coupler.h) for one `SoftBody` (with no registered planes) and one `Sphere` or `Box`. Use [`RigidSoftNetwork`](include/physics/coupling/rigid_soft_network.h) when coupling multiple rigid bodies or half-space planes ([`rigid_soft_network.cpp`](src/coupling/rigid_soft_network.cpp), [`coupling_kernel.h`](src/coupling/coupling_kernel.h)).

| Create status | Meaning |
| --- | --- |
| `Created` | Mesh snapshot and solver scratch are ready. Non-2-manifold boundary edges still allow `Sphere` contacts while disabling `Box`. |
| `InvalidMesh` | Empty mesh, invalid indices or masses, degenerate rest element or no exterior boundary. |
| `NonconformingMesh` | An interior face is shared by more than two tetrahedra or has inconsistent orientation. |
| `NumericalFailure` | Conditioning, scale or allocation failure while preparing workspace. |

| `RigidSoftStepStatus` | Meaning |
| --- | --- |
| `Stepped` | Force and torque balance and contact gaps are certified, new states are committed and dynamic loads are cleared. |
| `InvalidInput` | Check that `soft` matches the snapshot, and check `dt`, friction, options, body states, loads, quaternions and stationary pins. |
| `UnsupportedConfiguration` | `Capsule` shape, `Box` on a non-2-manifold boundary, soft planes in `RigidSoftCoupler`, or soft planes above `soft_plane_capacity()`. |
| `IndeterminateGeometry` | Deformed geometry is inverted, enclosed or has an ambiguous contact normal. |
| `NoConvergence` | The solver ran out of geometry refreshes, contact passes or inner Newton-CG iterations. |
| `NumericalFailure` | Arithmetic overflowed or coordinate precision could not resolve the requested tolerances. |

- `SoftBodyPlane`s act only on FEM nodes and `RigidPlane`s act only on dynamic rigid bodies. Rigid-soft contacts use `soft_friction`; rigid-rigid and rigid-plane contacts combine friction by geometric mean.
- `soft.gravity()` persists across steps, while nodal `forces()` and dynamic rigid loads clear on `Stepped`. `RigidSoftNetwork` applies `rigid_gravity()` (initially zero) and leaves static rigid bodies untouched; `RigidSoftCoupler` takes rigid weight each tick via [`apply_force`](include/physics/dynamics/rigid_body.h) and zeroes static rigid velocities and loads.
- Creation, `add_rigid_body`, `add_rigid_plane` and `reserve_soft_planes` allocate workspace up front and may invalidate `rigid_bodies()` spans. `step()` performs zero heap allocations and leaves all bodies byte-for-byte unchanged on failure.
- Each solver handles one `SoftBody`, uses Backward Euler numerical damping and smoothed friction, checks discrete step endpoints without CCD, and excludes `Capsule` coupling and soft self-collision.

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

| [CMake target](CMakeLists.txt) | Headers and entry points | Scope |
| --- | --- | --- |
| `physics_coupling` | [`rigid_soft_network.h`](include/physics/coupling/rigid_soft_network.h), [`rigid_soft_coupler.h`](include/physics/coupling/rigid_soft_coupler.h) | Multi-body `RigidSoftNetwork` and single-pair `RigidSoftCoupler` |
| `physics_softbody` | [`soft_body.h`](include/physics/softbody/soft_body.h) | Tetrahedral FEM ([`fem_kernel.h`](src/softbody/fem_kernel.h)), stationary pins and frictional planes |
| `physics_world` | [`physics_world.h`](include/physics/world/physics_world.h) | Discrete multi-body rigid stepping for spheres and boxes |
| `physics_response` | [`normal_impulse.h`](include/physics/response/normal_impulse.h), [`manifold_impulse.h`](include/physics/response/manifold_impulse.h), [`manifold_position.h`](include/physics/response/manifold_position.h) | Single normal impulse, 1 to 4 point Coulomb impulses ([`coulomb_block.h`](src/response/coulomb_block.h)) and pose correction |
| `physics_geometry` | [`shapes.h`](include/physics/geometry/shapes.h), [`support.h`](include/physics/geometry/support.h), [`gjk.h`](include/physics/geometry/gjk.h), [`epa.h`](include/physics/geometry/epa.h), [`contact.h`](include/physics/geometry/contact.h) | Spheres, boxes and capsules, support queries, GJK, EPA and contact manifolds ([`box_box_manifold.cpp`](src/geometry/box_box_manifold.cpp)) |
| `physics_dynamics` | [`mass_properties.h`](include/physics/dynamics/mass_properties.h), [`rigid_body.h`](include/physics/dynamics/rigid_body.h) | Sphere and box inertia (`mass == 0` is static), world-space loads and free-body integration |
| `physics_math` | [`vec3.h`](include/physics/math/vec3.h), [`mat3.h`](include/physics/math/mat3.h), [`quat.h`](include/physics/math/quat.h), [`transform.h`](include/physics/math/transform.h) | Header-only `double` vectors, row-major `Mat3`, quaternions and rigid transforms |
| `buro_viewer` *(optional)* | [`viewer/CMakeLists.txt`](viewer/CMakeLists.txt), [`viewer/main.cpp`](viewer/main.cpp) | OpenGL 3.3 demo viewer (`-DBURO_BUILD_VIEWER=ON`) |

- [Shapes](include/physics/geometry/shapes.h) use box **half-extents**. [Box inertia](include/physics/dynamics/mass_properties.h) takes **full side lengths**. Capsule `half_length` excludes both caps along local Y.
- Use finite `double` values, right-handed Y-up coordinates, column vectors, radians and unit Hamilton quaternions `(w, x, y, z)` (`a * b` applies `b` first).
- [`relative_transform(world_from_a, world_from_b)`](include/physics/math/transform.h) maps B into A. GJK, EPA and manifold normals use A's frame; each contact anchor uses its own body's local frame.
- Standalone [`SoftBody::step`](include/physics/softbody/soft_body.h) and [`PhysicsWorld::step`](include/physics/world/physics_world.h) also perform zero heap allocations during `step()` and roll back all state on failure.

<details>
<summary>Mesh conditioning and GJK/EPA bounds</summary>

With `ε` equal to machine epsilon for `double`, `r = 64 * ε`, longest rest edge `L` and rest edge matrix `Dm`, [`create_soft_body`](include/physics/softbody/soft_body.h) requires `det(Dm / L) > r`, Frobenius condition number `||Dm||_F * ||Dm^-1||_F < 2^23` and Poisson ratio bounded away from `-1` and `0.5`.

Only `GJKStatus::Separated` ([`gjk.h`](include/physics/geometry/gjk.h), [`gjk.cpp`](src/geometry/gjk.cpp)) supplies a normal from A to B; `WithinTolerance` reports `distance == 0` and can mean a small gap, touching or overlap. [`epa_penetration`](include/physics/geometry/epa.h) ([`epa.cpp`](src/geometry/epa.cpp)) populates approximate witnesses only on `Penetrating`; use `normal_separation_upper_bound` for motion along `geometry->normal`.

</details>
