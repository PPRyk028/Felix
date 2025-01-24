# Buro Engine

Buro Engine is a C++20 library for convex collision queries, rigid-body simulation and tetrahedral FEM soft bodies with frictional plane contact. `PhysicsWorld` and `SoftBody` step independently in this snapshot.

## Build and test

Run these commands from the engine directory with CMake 3.20 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --no-tests=error --output-on-failure
```

With MinGW, put the runtime DLLs on `PATH` or configure with `-DCMAKE_EXE_LINKER_FLAGS=-static`.

[Soft-body tests](tests/soft_body_tests.cpp) | [Soft-body stability](tests/soft_body_stability_tests.cpp) | [World stepping](tests/physics_world_tests.cpp) | [World stability](tests/physics_world_stability_tests.cpp) | [Contact manifolds](tests/contact_manifold_tests.cpp) | [GJK](tests/gjk_tests.cpp) | [EPA](tests/epa_tests.cpp)

## Drop a soft tetrahedron onto a floor

Place `soft_drop.cpp` and the following `CMakeLists.txt` in a new project directory.
Put the engine sources in its `BuroEngine/` subdirectory.

```cmake
cmake_minimum_required(VERSION 3.20)
project(SoftDrop LANGUAGES CXX)

add_subdirectory(BuroEngine)
add_executable(soft_drop soft_drop.cpp)
target_link_libraries(soft_drop PRIVATE physics_softbody)
```

In `soft_drop.cpp`, a 1 m right tetrahedron starts at `y = 0.5` above a frictional floor at `y = 0`.
After two simulated seconds, `soft_drop` prints the lowest vertex height and the apex height. Expect a base near `0` (within `gap_tolerance`) and an apex around `0.977` under its own weight.

```cpp
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <algorithm>
#include <array>
#include <iostream>

int main() {
    using physics::math::Vec3;
    namespace sb = physics::softbody;

    const std::array<Vec3, 4> rest{{
        {0.0, 0.5, 0.0},
        {1.0, 0.5, 0.0},
        {0.0, 1.5, 0.0},
        {0.0, 0.5, 1.0},
    }};
    const std::array<sb::TetrahedronIndices, 1> tets{{{0, 1, 2, 3}}};
    auto created = sb::create_soft_body(rest, tets, {1e5, 0.3, 1000.0});
    if (created.status != sb::SoftBodyCreateStatus::Created) {
        return 1;
    }

    sb::SoftBody& body = *created.body;
    body.set_gravity({0.0, -9.81, 0.0});
    if (!body.add_plane({{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.5})) {
        return 1;
    }

    for (int i = 0; i < 240; ++i) {
        const auto step = body.step(1.0 / 120.0);
        if (step.status != sb::SoftBodyStepStatus::Stepped) {
            std::cerr << "Step failed at tick " << i + 1 << '\n';
            return 1;
        }
    }

    double min_y = body.positions()[0].y;
    for (const Vec3& x : body.positions()) {
        min_y = std::min(min_y, x.y);
    }
    std::cout << min_y << ' ' << body.positions()[2].y << '\n';
}
```

## Create and step a soft body

[`create_soft_body`](include/physics/softbody/soft_body.h) validates the reference mesh and material, computes lumped nodal masses and preallocates solver workspace. [`SoftBody::step`](include/physics/softbody/soft_body.h) advances one Backward Euler step ([`fem_kernel.h`](src/softbody/fem_kernel.h), [`soft_body.cpp`](src/softbody/soft_body.cpp)) using Smith, de Goes and Kim (2018, Eq. 14) hyperelasticity and matrix-free projected Newton-CG with 3x3 block-Jacobi Cholesky preconditioning.

| `SoftBodyCreateStatus` | Meaning |
| --- | --- |
| `Created` | `body` holds a move-only `SoftBody` at rest with zero velocities. |
| `InvalidMaterial` | Requires finite `youngs_modulus > 0`, `density > 0` and `-1 < poisson_ratio < 0.5`. |
| `InvalidMesh` | Check for an empty mesh, nonfinite or unreferenced vertices, bad tet indices or a mismatched `pinned` array. |
| `DegenerateElement` | A rest tetrahedron is inverted, nearly flat or exceeds the `2^23` Frobenius condition bound. |
| `NumericalFailure` | Material or element scales overflowed, underflowed or lost conditioning near `poisson_ratio` `-1` or `0.5`. |

| `SoftBodyStepStatus` | Meaning |
| --- | --- |
| `Stepped` | Free-node force balance and plane gaps are certified, states are updated and nodal `forces()` are cleared. |
| `InvalidInput` | Check `dt`, options, nodal state, gravity, stationary pins and pin clearance against registered planes. |
| `NoConvergence` | The solver ran out of Newton, CG, line-search or contact passes before meeting its tolerances. |
| `NumericalFailure` | Arithmetic overflowed or coordinate precision could not resolve the requested tolerances. |

- `create_soft_body` and `add_plane` allocate all workspace up front. `step()` allocates no heap memory, even after a move, and leaves `positions()`, `velocities()` and `forces()` byte-for-byte unchanged on any failure.
- `pinned` may be empty (all vertices free) or carry one flag per vertex. Pinned vertices must stay at their exact `rest_positions()` with zero velocity. `forces()` clear after each successful step while `gravity()` persists.
- `add_plane` expects a finite point, a unit outward normal and nonnegative friction, returning `false` without changes on bad input. Because half-space distance is affine, keeping every vertex above `-gap_tolerance` keeps every tetrahedron inside the plane or convex room.
- Plane contacts run cold-start augmented-Lagrangian passes with smoothed Coulomb friction. Sustained tangential load below the slip limit creeps at `O(friction_smoothing_velocity)`, and Backward Euler provides the only damping.
- Rigid-soft coupling, curved or bounded obstacles, self-collision, CCD and moving pins are not part of standalone `SoftBody`.

<details>
<summary>Step options and rest-mesh bounds</summary>

| `SoftBodyStepOptions` field | Default | Meaning |
| --- | --- | --- |
| `absolute_force_tolerance`, `relative_force_tolerance` | `1e-8`, `1e-7` | Free-node force residual tolerances |
| `gap_tolerance` | `1e-6` | Allowed plane penetration [m] |
| `friction_smoothing_velocity` | `1e-3` | Tangential friction smoothing speed [m/s] |
| `max_outer_iterations`, `max_cg_iterations` | `64`, `256` | Newton and inner CG limits per pass |
| `max_line_search_trials`, `max_contact_passes` | `24`, `32` | Backtracking trials and AL pass limits |

With `ε` equal to machine epsilon for `double`, `r = 64 * ε`, longest rest edge `L` and rest edge matrix `Dm`, `create_soft_body` requires:

```text
det(Dm / L) > r
kappa_F(Dm) = ||Dm||_F * ||Dm^-1||_F < 2^23
max(||Dm * Dm^-1 - I||_F, ||Dm^-1 * Dm - I||_F) <= r * kappa_F
r * max(ratio, 1 / ratio) < 1,   where ratio = (1 + nu) / (1 - 2 * nu)
```

</details>

## Targets and lower-level APIs

| [CMake target](CMakeLists.txt) | Headers | Scope |
| --- | --- | --- |
| `physics_softbody` | [`soft_body.h`](include/physics/softbody/soft_body.h) | Tetrahedral FEM, stationary pins and frictional half-space planes |
| `physics_world` | [`physics_world.h`](include/physics/world/physics_world.h) | Discrete multi-body rigid stepping for spheres and boxes |
| `physics_response` | [`normal_impulse.h`](include/physics/response/normal_impulse.h), [`manifold_impulse.h`](include/physics/response/manifold_impulse.h), [`manifold_position.h`](include/physics/response/manifold_position.h) | Single normal impulse, 1 to 4 point Coulomb impulses ([`coulomb_block.h`](src/response/coulomb_block.h)) and pose correction |
| `physics_geometry` | [`shapes.h`](include/physics/geometry/shapes.h), [`support.h`](include/physics/geometry/support.h), [`gjk.h`](include/physics/geometry/gjk.h), [`epa.h`](include/physics/geometry/epa.h), [`contact.h`](include/physics/geometry/contact.h) | Spheres, boxes and capsules, support queries, GJK, EPA and contact manifolds ([`box_box_manifold.cpp`](src/geometry/box_box_manifold.cpp)) |
| `physics_dynamics` | [`mass_properties.h`](include/physics/dynamics/mass_properties.h), [`rigid_body.h`](include/physics/dynamics/rigid_body.h) | Sphere and box inertia (`mass == 0` is static), world-space loads and free-body integration |
| `physics_math` | [`vec3.h`](include/physics/math/vec3.h), [`mat3.h`](include/physics/math/mat3.h), [`quat.h`](include/physics/math/quat.h), [`transform.h`](include/physics/math/transform.h) | Header-only `double` vectors, row-major `Mat3`, quaternions and rigid transforms |

- [Shapes](include/physics/geometry/shapes.h) use box **half-extents**. [Box inertia](include/physics/dynamics/mass_properties.h) takes **full side lengths**. Capsule `half_length` excludes both caps along local Y.
- Use finite `double` values, right-handed Y-up coordinates, column vectors, radians and unit Hamilton quaternions `(w, x, y, z)` (`a * b` applies `b` first).
- [`relative_transform(world_from_a, world_from_b)`](include/physics/math/transform.h) maps B into A. GJK, EPA and manifold normals use A's frame; each contact anchor uses its own body's local frame.
- `PhysicsWorld` uses zero restitution, skips static-static pairs, returns `UnsupportedPair` when a dynamic pair includes a capsule, allocates nothing during `step()` and rolls back all bodies on failure.

<details>
<summary>GJK and EPA bounds</summary>

Only `GJKStatus::Separated` ([`gjk.h`](include/physics/geometry/gjk.h), [`gjk.cpp`](src/geometry/gjk.cpp)) supplies a normal from A to B. `WithinTolerance` reports `distance == 0` and can mean a small gap, touching or overlap.

[`epa_penetration`](include/physics/geometry/epa.h) ([`epa.cpp`](src/geometry/epa.cpp)) populates approximate witnesses only on `Penetrating`. Use `normal_separation_upper_bound` for motion along `geometry->normal`; `minimum_depth_upper_bound` may apply to another direction.

</details>
