# Buro Engine

Buro Engine is a C++20 library for 3D math, support mapping and GJK distance queries between spheres, boxes and capsules.

## Build and test

Run these commands from the engine directory with CMake 3.20 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --no-tests=error --output-on-failure
```

With MinGW, put the runtime DLLs on `PATH` or configure with `-DCMAKE_EXE_LINKER_FLAGS=-static`.

[Math tests](tests/math_tests.cpp) | [Support mapping tests](tests/support_tests.cpp) | [GJK distance tests](tests/gjk_tests.cpp)

## Measure a gap

Place `gap.cpp` and the following `CMakeLists.txt` in a new project directory.
Put the engine sources in its `BuroEngine/` subdirectory.

```cmake
cmake_minimum_required(VERSION 3.20)
project(Gap LANGUAGES CXX)

add_subdirectory(BuroEngine)
add_executable(gap gap.cpp)
target_link_libraries(gap PRIVATE physics_geometry)
```

In `gap.cpp`, place two unit spheres three units apart. The program prints their surface gap, `1`.

```cpp
#include "physics/geometry/gjk.h"
#include "physics/geometry/shapes.h"
#include "physics/math/transform.h"

#include <iostream>

int main() {
    namespace geo = physics::geometry;
    using physics::math::Transform;

    const Transform world_from_a{};
    const Transform world_from_b{{3.0, 0.0, 0.0}, {}};
    const auto b_to_a = physics::math::relative_transform(world_from_a, world_from_b);
    const auto result = geo::gjk_distance(geo::Sphere{1.0}, geo::Sphere{1.0}, b_to_a);
    if (result.status != geo::GJKStatus::Separated) {
        return 1;
    }
    std::cout << result.distance << '\n';
}
```

## Read the result

Check [`GJKResult::status`](include/physics/geometry/gjk.h) first. Only `Separated` supplies a normal.
Both witnesses (`point_a`, `point_b`) and the normal use **A's local frame**.

| Status | What you can use |
| --- | --- |
| `Separated` | Positive witness distance, finite converged bounds and a unit normal from A to B. |
| `WithinTolerance` | `distance` is zero. The upper bound is at or below the proximity threshold. |
| `OriginEnclosed` | The retained tetrahedron strictly encloses the origin. Distance and both bounds are zero. |
| `NoConvergence` | Any finite estimates and bounds are provisional. |
| `NumericalFailure` | Distance and bounds are NaN. Discard the witnesses. Use `simplex` and `iterations` for diagnosis. |

`WithinTolerance` can mean a small gap, touching or overlap. GJK does not measure
penetration depth. Neither failure status establishes overlap or separation.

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

## Geometry and coordinates

| [Shape](include/physics/geometry/shapes.h) | Dimensions |
| --- | --- |
| `Sphere` | Positive radius |
| `Box` | Positive **half-extents** along local X, Y and Z |
| `Capsule` | Positive radius and nonnegative half-length along local Y, excluding the caps |

- Use finite `double` values, right-handed Y-up coordinates, column vectors and radians.
- Supply unit [Hamilton quaternions](include/physics/math/quat.h) in `(w, x, y, z)` order. The product `a * b` applies `b` first.
- [`relative_transform(world_from_a, world_from_b)`](include/physics/math/transform.h) maps B-local points into A's frame.
- [Support mapping](include/physics/geometry/support.h) gives a local extreme point (`support_local`) or A-local witnesses and their difference (`support_minkowski`).
