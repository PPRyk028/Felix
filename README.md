# Buro Engine

A minimal C++20 foundation for a 3D physics engine. Currently implemented:
header-only `Vec3`, `Mat3`, `Quat`, and rigid `Transform`, with no dependencies.
Collision detection, dynamics, solvers, and soft-body simulation are outside the
current scope.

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
All APIs are in `physics::math`; include the relevant `physics/math/*.h` header.
The standalone `math_tests` executable checks failures without `assert`.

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
