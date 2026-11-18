# Buro Engine

A minimal C++20 foundation for a 3D physics engine. Currently implemented:
`Vec3`, `Mat3`, `Quat`, rigid `Transform`, mass properties, independent rigid-body
dynamics, convex support mapping, 3D GJK distance queries, EPA penetration with
approximate witnesses, analytical contact candidates, and single-contact normal
impulse response, with no dependencies.
Math, dynamics, and support mapping are header-only; GJK, EPA, and contact
generation have compiled implementations. Contact manifolds, integrated collision
simulation, constraint solvers, and soft-body simulation are outside the current scope.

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
`physics/dynamics/`. Link `physics_geometry` for convex support APIs in
`physics::geometry` under `physics/geometry/`, including GJK, EPA, and contacts.
All ten core test executables (`math_tests`, `rigid_body_tests`, `support_tests`,
`gjk_tests`, `epa_seed_tests`, `epa_expand_tests`, `epa_witness_tests`, `epa_tests`,
`contact_tests`, `normal_impulse_tests`)
check failures without `assert` and build with warnings treated as errors, as does
the compiled geometry library. Seed, expansion, and witness tests have a private
include path to `src/`; the public EPA tests use only public include paths.

## Optional OpenGL viewer

On Windows, use a C++20/C toolchain and CMake 3.20+:

```powershell
cmake -S . -B build-viewer -DBURO_BUILD_VIEWER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-viewer --config Release --target buro_viewer
.\build-viewer\viewer\Release\buro_viewer.exe
```

The last path is for Visual Studio's multi-configuration generator; with Ninja
or MinGW Makefiles, run `.\build-viewer\viewer\buro_viewer.exe`. As with the
physics tests, MinGW runtime DLLs must be on `PATH`, or configure static runtime
linking with `-DCMAKE_EXE_LINKER_FLAGS=-static`. An OpenGL 3.3-capable graphics
driver is required. The 800 × 600 **Buro Viewer** window displays a rotating
unit box, a sphere, and an upright capsule with per-fragment Blinn–Phong lighting.
Left/Right orbit horizontally, Up/Down change elevation, W zooms in, and S zooms
out. Escape or the window's close button exits. Camera movement uses elapsed frame
time; elevation is limited to ±1.4 radians to avoid the world-up singularity and
distance stays at least 3 units to keep the eye outside the shapes. The camera
initially looks at the origin from distance 6.5 and elevation 25 degrees.

GLFW 3.5.1 creates the window/context and handles input/events. It is fetched
from the official source archive with a pinned SHA-256; the first enabled
configure requires network access. Vendored GLAD2 2.0.8 code loads OpenGL 3.3
Core function pointers through GLFW; building needs no Python or generator.
Vertices interleave local positions (attribute 0) and outward normals (attribute
1). The box uses separate face normals at shared corners to keep edges sharp.
The sphere uses latitude-longitude rings, wraps the seam to the first longitude,
and uses triangle fans at the poles to avoid collapsed faces. The capsule follows
Buro's local Y axis and half-length convention: its cylinder spans
`[-half_length, +half_length]`, and a hemisphere extends from each end.
Both junctions share positions and radial normals. At zero half-length the
cylinder band is omitted, giving the same mesh as a sphere at equal resolution.
Analytical normals shade the curved surfaces smoothly.

The CPU generator produces render approximations of the exact collision shapes
without OpenGL or physics simulation. The viewer uploads all three vertex ranges
to one VBO at startup and draws each with a separate rigid transform. The vertex
shader applies
`Projection * View * Model * local_position` using three separate uniforms and
passes world positions and normals to the fragment shader. A rigid Model matrix
transforms normals with its rotation alone; a future general affine transform
with nonuniform scale would require the inverse transpose of its linear part.

The fragment shader normalizes the interpolated normal and combines an ambient
approximation of indirect light, Lambert diffuse light from `max(N · L, 0)`, and
a white Blinn–Phong highlight using the normalized half-vector between light and
view directions. Direct specular applies only to light-facing surfaces. The light
stays fixed at `(2.5, 3.5, 4.0)` in world space, while camera motion changes the
view direction and can move the highlight.

The box and sphere are Buro dynamic rigid bodies. World-space springs pull
them toward fixed anchors, and linear damping keeps the motion bounded. The
box spins from its initial angular velocity. The capsule is static because
Buro does not yet provide capsule inertia. There is no collision response,
constraint solving, or PhysicsWorld.

Physics advances at a fixed 120 Hz independently of the render rate. A frame
contributes at most 150 ms and runs at most 16 steps; excess whole-step time
is discarded, leaving the fractional remainder. Minimized windows wait for
events without adding the wait to the accumulator. For display, the remainder
blends the last two physics poses using linear translation and shortest-path
quaternion SLERP. This adds about one step of visual latency and never feeds
back into physics.

The Box–Sphere overlay queries the exact convex shapes at the same interpolated
poses used for drawing. Press **1** to restart live physics, **2** for a paused
separated pose, or **3** for a paused overlapping pose. In either paused mode,
hold **J** or **L** to move the sphere toward or away from the box along world X.
These controls edit and synchronize the paused body poses; query results never
change them or apply collision response at a physics step.

Cyan and orange crosses mark the A and B witnesses. A yellow segment shows
certified GJK separation; its normal points from A to B. A pink segment joins
the approximate EPA witnesses, and a green arrow from B points in the direction
to move B out of A. The arrow has a fixed display length. Both witnesses are
returned in A-local space, so both use A's world transform; normals use only
its rotation. Lines are drawn over the lit meshes so even interior witnesses
remain visible. EPA witnesses can lie slightly inside the shapes and are not
exact surface contacts or a contact manifold.

The title reports GJK distance, or the EPA final-face depth estimate, global
minimum-depth bounds, and a separate upper bound for displacement along the
returned normal. The global upper bound need not suffice along that direction.
Unresolved queries show their status and stage without drawing old witnesses.

View places the orbit
camera looking down its local -Z axis, and Projection provides a 50-degree
vertical perspective with near/far planes 0.1/100 and OpenGL NDC depth `[-1, 1]`.

Buro math uses double precision, right-handed Y-up coordinates, column vectors,
and row-major `Mat3` storage. The viewer explicitly copies matrix elements into
column-major `std::array<float, 16>` upload buffers; `glUniformMatrix4fv` uses
`GL_FALSE`, with no reinterpretation of Buro matrix memory. A 24-bit depth buffer
is requested and depth testing determines occlusion. Each frame clears color and
depth, draws `GL_TRIANGLES`, then swaps buffers. The framebuffer-size callback
updates the viewport and the projection uses current framebuffer pixel dimensions,
preserving aspect on resize. A zero-sized minimized framebuffer skips drawing and
waits for events without accumulating idle camera motion.

The viewer links GLFW, GLAD, `physics_dynamics`, and the public
`physics_geometry` queries. Both physics targets use `physics_math`.
Graphics dependencies remain outside the
physics libraries. `BURO_BUILD_VIEWER` defaults to `OFF`: physics-only builds
fetch no graphics dependencies and retain the existing eight CTest suites.
Viewer builds add CPU-only mesh, simulation, and collision debug suites; the interactive viewer
is not registered as a CTest test.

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

## Convex support mapping

Shapes contain only local geometry, centered at the origin:

- `Sphere(radius)`: positive finite radius.
- `Box(half_extents)`: positive finite X/Y/Z half-extents; axis-aligned locally.
  These differ from the full side lengths used for box mass properties.
- `Capsule(radius, half_length)`: positive finite radius and nonnegative finite
  half-length of the central segment, excluding caps. Segment endpoints are
  `(0, -half_length, 0)` and `(0, +half_length, 0)` along local Y. Zero half-length
  is a sphere. The sum of radius and half-length must also be finite.

Constructors throw `std::invalid_argument` for invalid or unrepresentable
dimensions. Private dimensions and read-only accessors preserve these invariants;
queries do not repeatedly validate them. `ConvexShape` is a fixed-size
`std::variant<Sphere, Box, Capsule>`; it must hold a value when queried, including
after any attempted emplacement that throws. No shape hierarchy or dynamic
allocation is used in support queries. Geometry depends only on the math module.

`support_local(shape, direction)` is overloaded for the three shapes and the
variant. It returns a point maximizing the dot product with the finite local
direction. Sphere support is `radius * unit(direction)`. Box support chooses each
signed half-extent. Capsule support adds the signed segment endpoint to the
spherical radial support. Support points need not be unique:

- A zero sphere direction chooses `(radius, 0, 0)`.
- Zero box components choose positive half-extents, including negative zero;
  an entirely zero direction therefore chooses the positive vertex.
- A capsule direction with zero Y chooses the positive segment endpoint. Its
  zero direction returns `(radius, half_length, 0)`.

Only exact zero selects the zero-direction policy. No epsilon cutoff discards
valid small directions. Radial directions are scaled by their largest component
before normalization, handling subnormal directions and directions whose norms
would overflow. Box sign selection uses the original components directly.

`support_minkowski(a, b, b_to_a, direction_a)` queries the Minkowski difference
in **A-local coordinates**. Compute `b_to_a = relative_transform(world_from_a, world_from_b)`
once outside a repeated query loop. The function queries A along `direction_a`,
rotates the opposite direction into B-local coordinates using the conjugate of
the relative rotation, queries B, and transforms B's witness into A-local space.
The returned `SupportPoint` contains `a`, `b`, and `w = a - b`, all in A-local
space. Translations affect witness points, not directions. The relative quaternion
must be unit, following the existing transform contract.

Pair queries rescale the direction before rotation to avoid unnecessary overflow
and underflow from its overall magnitude. All finite direction magnitudes are
accepted under the finite-input contract, but component ratios below the range
of `double` may round to zero during rescaling; cancellation and rotation rounding
can affect choices near tied maxima. Positive direction scaling is invariant up
to this rounding and requires that the scaled input itself remain representable.
Dimensions, transforms, transformed witnesses, and their difference must permit
representable intermediate arithmetic. Extreme geometry/translations can still
overflow or lose small separations through cancellation; this layer provides no
extended-precision or error-bound framework.

Support tests compare analytical support values and independent surface samples,
check membership and direction scaling, and cover all nine ordered shape pairs
under nontrivial rotations/translations. They also verify invariance under a
common world transform, zero/tied directions, subnormal/large directions, and
unequal dimensions. GJK provides distance queries and simplex witnesses. EPA
implements seed construction, polytope expansion, and penetration-depth
approximation through the public `epa_penetration()` API, with barycentric witness
reconstruction. EPA witnesses are approximate convex combinations, not necessarily
exact surface contact points. Numerical uncertainty and explicit failure statuses
remain part of the contract; contact and near-contact configurations can remain
unresolved. Contact manifolds, collision response, and constraint solvers remain
unimplemented.

## GJK distance queries

`gjk_distance(a, b, b_to_a, options)` uses the same precomputed relative transform
and A-local coordinate convention as `support_minkowski`. Shapes must hold valid
values and the relative rotation must be unit. The function checks finite
transform components and valid numerical options at entry. It allocates no heap
memory and uses at most four support vertices. The substantial non-template
numerical implementation lives in `src/geometry/gjk.cpp`; link `physics_geometry`.

`GJKSimplex` retains up to four complete `SupportPoint` values, active weights,
and a count. `reduce_simplex(simplex)` independently computes the closest point
to the origin, reduces active vertices, and assigns nonnegative barycentric
weights summing approximately to one. It returns an optional `SimplexClosest`;
failure leaves the input unchanged. Input witness coordinates must be finite and
preserve `w = a - b`; active Minkowski coordinates and count are checked.

Reduction exhaustively considers vertices, segment interiors, and triangle
interiors, then tests strict tetrahedral enclosure. Segment projection is clamped
through explicit endpoint tests without squaring a tiny or huge edge length.
Triangle barycentrics use the plane normal. Coincident, collinear, thin, and
coplanar features reduce to valid lower-dimensional candidates. Exact rounded
distance ties retain the first candidate in vertex/edge/face index order.

Simplex coordinates are divided by their maximum absolute component before
geometric calculations. With `g = 128 * double_epsilon`, triangle area is compared
with `g * edge_scale^2`; edges below `g` in normalized coordinates are unresolved
for face calculations. A normalized tetrahedron must have determinant magnitude
above `8*g`, and every barycentric weight must exceed `(8*g)/abs(determinant)` to
certify strict enclosure. This conservative volume error allowance prevents thin
tetrahedra or boundary points from being labeled strictly enclosing.

For the query, let `S` be the maximum of A's extent, B's extent, and the largest
absolute relative translation component. Extent means sphere radius, maximum box
half-extent, or capsule radius plus segment half-length. Define the length
roundoff budget `E = 256 * double_epsilon * S`. It must be representable and
positive. No arbitrary minimum physical size is imposed.

The simplex and reconstructed witnesses provide an upper bound padded by `E`.
Each opposite-closest-point support query provides a lower bound
`max(0, -dot(direction, support.w) - E)`; the strongest lower bound is retained.
Scaled dot products avoid unnecessary intermediate overflow. Nonfinite or
contradictory bounds are numerical failure, never convergence.

`GJKOptions` separates these controls:

- Distance accuracy: absolute length tolerance (default zero) plus relative
  distance tolerance (default `1e-8`, requesting roughly eight relative digits).
  The effective allowed bound gap also includes `4*E` for numerical roundoff.
- Proximity: absolute length tolerance (default zero) plus relative proximity
  tolerance (default `1024*double_epsilon`) times `S`.
- Support-query budget: default 128, including initialization. Zero returns
  `NoConvergence` without support queries; negative limits are invalid.

Initialization uses the relative center direction, choosing +X only when centers
coincide exactly. A separated result requires the lower bound to exceed the
proximity tolerance and the bound gap to meet effective distance accuracy.
Duplicate support points and four consecutive upper-bound stalls are explicit
`NoConvergence` exits unless bounds have already justified convergence. The last
permitted support point is reduced before exhaustion is reported.

`GJKResult` retains the final simplex, support-query count (`iterations`), distance,
lower/upper bounds, A-local `point_a`/`point_b`, and an optional A-to-B unit normal:

| Status | Meaning and valid fields |
| --- | --- |
| `Separated` | Reliable positive separation, converged finite bounds, barycentric witnesses, and unit normal. Distance equals witness separation. |
| `WithinTolerance` | Upper bound is within proximity tolerance; reported distance is zero. Touching, shallow gaps, and overlap are indistinguishable. No normal. |
| `OriginEnclosed` | A reliable nondegenerate tetrahedron strictly encloses the origin. Distance and bounds are zero; full simplex retained. No normal. |
| `NoConvergence` | Budget, stagnation, or unresolved geometry prevented certification. Finite bounds and witnesses, if available, are best estimates, not converged answers. No normal. |
| `NumericalFailure` | Invalid options/transform or unreliable/unrepresentable arithmetic. Distance and bounds are NaN; witnesses are invalid. Final simplex/count remain diagnostic. |

Zero-distance barycentric witnesses need not be surface contact points. The
internal EPA seed builder inspects the actual simplex: zero distance can leave a
segment or triangle, and four vertices alone do not establish a valid polytope.
No vertices are fabricated for EPA; no penetration depth is computed.

The algorithm uses ordinary double arithmetic with conservative local error
allowances, not exact predicates or interval arithmetic. Very ill-conditioned
geometry, extreme component ratios, lost small separations, underflowed error
budgets, or overflowing transforms can produce `NoConvergence` or
`NumericalFailure`. Supported arithmetic must remain representable; tests include
physical scales from `1e-100` to `1e100`, rather than promising universal absolute
accuracy. Degenerate simplex geometry is handled explicitly; ambiguous numerical
termination is never reinterpreted as separation.

Tests cover every simplex feature and degeneracy, barycentric reconstruction,
randomized convex optimality certificates, analytical shape distances, independent
point/segment-to-box and segment-to-segment references, all ordered shape pairs,
rigid invariance, witness swapping, near-touching/overlap, and failure semantics.

## Internal EPA seed construction (Step 3.3A)

`src/geometry/epa_seed.h` and `.cpp` implement only a verified starting hull.
This module computes neither penetration depth nor contact witnesses; the public
query composes it with expansion and reconstruction below. All vertices,
witnesses, and face geometry remain A-local.
`build_epa_seed(a, b, b_to_a, gjk, limits)` requires the GJK result and its support
vertices to come from exactly that shape pair and relative transform. Witness
provenance is a caller contract; finiteness and `w = a - b` are checked.

`Separated`, `NoConvergence`, and `NumericalFailure` GJK results return
`IneligibleGJK` without support queries. `WithinTolerance` and `OriginEnclosed`
are eligible, but neither is accepted as proof. Every successful result is
independently checked as a three-dimensional, closed, outward-oriented convex
polytope that strictly encloses the origin beyond its uncertainty margin.

The fixed-size internal representation contains:

- `SeedHull`: at most 32 complete `SupportPoint` vertices and 64 triangular faces,
  active counts, a coordinate scale, and an interior reference point.
- `SeedFace`: three vertex indices, an outward unit normal, and a signed plane
  offset in physical length units. These are hull planes, not penetration output.
- `SeedEdge`: a directed pair of indices for horizon construction.
- `SeedResult`: explicit status, support-query count, and an optional hull present
  only on `Success`. Failure never exposes partial geometry as a certified seed.

The default support budget is 64 queries, including candidate acquisition. Limits
can be lowered within the fixed capacities. A triangular closed convex hull with
32 vertices has 60 faces; 64 face slots and 192 temporary directed edges provide
bounded local construction storage. Workspace exhaustion is explicit rather than
allocating. These are tested seed limits, not a promise that every configuration
will fit or converge. No allocation occurs inside construction loops.

Original candidates are deduplicated, keeping the first witness at a tied
position. A reliable triangle samples both normal directions. A segment uses a
least-aligned coordinate axis to form a stable perpendicular frame, then samples
three directions 120 degrees apart in that plane. A point, or an unresolved
segment, samples the six coordinate directions. Coordinate directions are also a
bounded fallback when the first samples do not yield reliable volume.

An exhaustive search over at most 32 candidates selects the largest reliably
nonzero tetrahedral volume, not necessarily the first four or an enclosing four.
Its centroid establishes outward orientation. This reference is kept separate
from the Minkowski origin and remains inside subsequent enlarged hulls. An
already enclosing tetrahedron is accepted only after full validation. Otherwise,
remaining candidates are inserted, then the most clearly violated origin-side
face drives additional support queries. Exact selection ties retain the earliest
face. A duplicate or insufficient support-plane progress cannot mean success.

Insertion identifies visible faces, cancels opposite directed edges, and orders
the remaining horizon into one closed loop. Open chains, branches, disconnected
loops, duplicate edges, degenerate replacement faces, and inconsistent orientation
are rejected. Retained faces and replacement fans are built in a bounded temporary
hull; unused interior vertices are compacted without altering retained witnesses.
The old hull is replaced only after the new one passes validation.

Validation checks distinct finite witnesses, nondegenerate faces, winding and
normal/offset agreement, the inward reference point, all vertex/plane convexity
conditions, exactly two oppositely oriented faces per edge, connectedness, and
the spherical Euler relation `F = 2*V - 4`. Final certification additionally
requires every outward signed offset to be strictly positive beyond its margin.
The internal tetrahedron, horizon ordering, insertion, and validator primitives
are testable separately. Storage-dependent geometry operations are shared with
expansion through bounded spans in `src/geometry/epa_hull.h` and `.cpp`. The seed
API, fixed capacities, constructor strategy, and failure policies are unchanged.

Predicates use coordinates divided by scale `S`, which includes geometry extents,
relative translation, witnesses, and Minkowski coordinates in the full builder.
For point-only primitives it is derived from their supplied coordinates. With
`p = 256*double_epsilon`, local edge scale `L`, and double-area magnitude `A`:

- Witness and duplicate-position allowances are normalized lengths of `p`.
- A face needs `A > 128*epsilon*L^2 + 4*p*L`.
- A tetrahedron needs determinant magnitude above
  `1024*epsilon*L^3 + 8*p*L^2`.
- Plane-side margin is `p*(1 + 8*L^2/A)`, accounting for normal conditioning.
  Physical length margins multiply this by `S`.

There is no universal minimum physical size or geometric inflation. Unrepresentable
error budgets, severe conditioning, or lost signs cause explicit failure; these
are conservative double-precision predicates, not exact arithmetic. Very shallow
overlap or near contact can remain unresolved. Seed failure alone does not classify
separation, touching, or penetration.

Statuses distinguish `Success`, `IneligibleGJK`, `NoEnclosingSeed` (duplicates,
insufficient progress, or no reliable volume/enclosure), `NoConvergence` (query
budget exhausted), `CapacityExceeded`, and `NumericalFailure` (invalid inputs or
unreliable geometric computation). Invalid limits outside the fixed workspace are
numerical input errors. Successful size is available from the optional hull counts.

Tests independently verify topology and geometry, all simplex dimensions,
transactional failures, exact/near contacts, and a six-vertex octahedron with no
strictly enclosing four-point subset. Fixed-seed random tests require at least
95% success in analytically guaranteed, well-conditioned overlaps, with half
starting from one-point GJK results; the current 120 cases all succeed. Additional
random sphere contacts and rotated-box separating-plane cases forbid false
success. Tests cover physical scales from `1e-100` to `1e100` and run under the
available undefined-behavior sanitizer as an additional verification step.

## Internal EPA polytope expansion (Step 3.3B)

`src/geometry/epa_expand.h` and `.cpp` implement
`GJKResult -> SeedHull -> EPAWorkspace -> expand_epa`. These are internal APIs;
they perform no final contact interpolation. The public wrapper is described
below. The seed,
shape pair, and precomputed B-to-A transform must have identical provenance.
All geometry and complete `SupportPoint` witnesses remain A-local for `C = A - B`.
Unit rotations and value-holding shape variants are caller contracts; finite
transform components and numerical options are checked at entry.

`EPAWorkspace` owns primary and scratch vectors, sized once at construction.
Defaults are 512 active vertices, 1024 faces, and 1024 additional support queries.
The workspace capacities and query options can be configured independently; the
smaller allocated/configured capacity applies. Capacities must be at least four
and permit representable index arithmetic; invalid construction throws
`std::invalid_argument` before iteration. Allocation failure also occurs at setup.
Do not resize its buffers. Active geometry occupies counted prefixes; an extra
inactive vertex slot permits transactional insertion and retirement of old
vertices even at the active limit. Horizon, fan, visibility, remapping, and full
validation scratch are preallocated. Import, closest-feature selection,
insertion, validation, and the expansion loop allocate no heap memory.

Import fully validates strict seed enclosure once, checks destination capacity,
then copies active supports, face records, interior reference, scale, and counts
exactly. It does not regenerate geometry or support queries. The accepted seed
constructor is unchanged. The shared span-based hull helpers contain its existing
scaled predicates, face orientation, complete validator, directed-horizon logic,
and witness-preserving compaction; they do not form a general mesh abstraction.

The closest-feature search scans all faces for the minimum supporting-plane
offset and all actual triangles for their closest boundary points. It reuses
`reduce_simplex` on each triangle, remaps its weights to the original three face
vertices, and requires agreement between global plane and triangle distances.
A candidate must also reconstruct the plane projection. Thus an earlier coplanar
triangle whose projection lies outside it cannot win merely by sharing the
minimum offset. Exact eligible distance ties retain the first face. Normal
renormalization also divides its plane offset by the same factor.

Insertion identifies visible faces, cancels opposite edges, and requires one
closed directed horizon. A preallocated candidate fan must preserve winding,
nondegeneracy, convexity, and strict origin enclosure. New faces are checked
against all vertices. Retained planes already satisfy the old hull invariants;
visibility establishes their relation to the new point. When numerical scale
increases, retained faces are reconstructed and checked again. Capacity and
`F = 2*V - 4` are checked before committing; compaction preserves complete
witnesses and remaps indices. Failure may alter inactive scratch, but never the
previous active hull. The complete validator remains available for focused tests
without repeating full global validation after every iteration.

For minimum normalized plane offset `h`, scale `S`, and the largest face-side
margin `m` defined above, closest-feature uncertainty is `E = 4*m*S`. The factor
four covers plane/triangle comparison, barycentric reconstruction, and normal
renormalization. The current lower estimate is `max(0, h - 4*m)*S`. A same-normal
support query uses `Q = max(S, support coordinate/witness scale)` and uncertainty
`E_q = max(E, 4*256*epsilon*Q)`. Its upper estimate is
`dot(normal, support.w/Q)*Q + E_q`. The best lower estimate increases by `max`;
the best upper estimate decreases by `min`, retaining their associated errors.
These are conservative ordinary-double estimates, not directed-rounding interval
certificates or exact predicates.

Requested accuracy is `absolute_tolerance + relative_tolerance*best_upper`, using
depth rather than world magnitude. Defaults are zero absolute tolerance and 1%
relative tolerance. Success requires the historical interval gap and the current
same-normal padded support/face gap both to meet that request, numerical
uncertainty at most half the request, and the selected feature compatible with
the interval. Roundoff is never added to the requested tolerance. Duplicate
supports, stalled insertion, or exhausted limits cannot independently certify
success. Slight bound reversal is unresolved; a larger contradiction is numerical
failure. Neither is clamped to equality, and contradictory bounds become NaN.

`EPAResult` retains additional support-query count, active counts, best diagnostic
bounds, and uncertainty. Only `Converged` certifies its optional `EPAFeature`:
face index, outward unit normal, physical plane offset, actual Minkowski closest
point, three face-order barycentric weights, lower estimate, and uncertainty.
The three corresponding complete `SupportPoint` records are also copied into
the result. Together with the caller's transform, these are the exact internal
inputs for Step 3.3C witness reconstruction; this expansion module does not
interpolate `point_a`/`point_b`. It also retains the final same-normal padded
support distance as `normal_separation_upper_bound` on convergence, without a new
support query or replacing the historical upper estimate. There is no
whole-workspace result copy.

Failures distinguish `InvalidOptions`, `InvalidSeed`, `CapacityExceeded`,
`NoConvergence` (budget, stalling, or unresolvable precision), and
`NumericalFailure`. Finite failure bounds are diagnostics, never a converged
penetration answer; no failure certifies a final feature. Limits are practical
budgets, not universal guarantees. Very thin faces, near contact, extreme component
ratios, overflow, and unrepresentable uncertainty can remain unresolved. Scales
`1e-100` through `1e100` are tested without promising universal absolute accuracy.

Tests include tetrahedron/octahedron/triangulated-box boundary features, coplanar
interior/edge/vertex ties, exact import preservation, independent edge/topology
checks, transactional failures, compaction, scale growth, query-prefix bound
monotonicity, symmetry, rigid invariance, and deterministic repetitions. Analytical
sphere, sphere-box, capsule-sphere, and capsule-capsule references, independent
15-axis OBB SAT, and contained capsule-box zonotope references cover all nine
ordered shape pairs. All 54 deterministic randomized overlaps converge against
independent references. Topology checks verify supporting planes, winding,
opposite shared edges, vertex use, and Euler's relation. Allocation counters audit
the numerical operations in ordinary and UBSan tests; ASan supplies its own
allocation operators and independently runs the geometric tests.

For reproducibility, concentric unit spheres (true depth 2), the deterministic
seed from the normal GJK/seed pipeline, and default 1% accuracy give:

| Vertex capacity | Status | Active vertices / faces | Additional queries | Relative lower-depth error / interval width |
| --- | --- | --- | --- | --- |
| 32 | CapacityExceeded | 32 / 60 | 28 | 13.5748% |
| 64 | CapacityExceeded | 64 / 124 | 60 | 6.03486% |
| 128 | CapacityExceeded | 128 / 252 | 124 | 3.28229% |
| 256 | CapacityExceeded | 256 / 508 | 252 | 1.58901% |
| 512 | Converged | 409 / 814 | 405 | 0.997229% |

Relative upper-depth error is about `3.05e-12` in these runs. Face capacities are
twice the listed vertex capacity. With 512 vertices, a 10% request converges at
39 vertices, 74 faces, and 35 queries (9.62002% gap); a 0.1% request exhausts
capacity at 512 vertices, 1020 faces, and 508 queries (0.798699% gap). A `1e-16`
relative request explicitly reports unresolved precision. These retained failure
cases explain the practical 512/1024 defaults without relaxing requested accuracy.
For a sphere, the necessary relative inradius error bound `2/V` follows from
covering its surface by vertex caps; it is a lower limit, not a prediction of the
algorithm's actual error or success.

## Public EPA penetration query (Step 3.3C)

Include `physics/geometry/epa.h` and link `physics_geometry`. No internal header,
rigid-body state, world object, or solver is needed:

```cpp
#include "physics/geometry/epa.h"

physics::geometry::ConvexShape a = physics::geometry::Sphere{1.0};
physics::geometry::ConvexShape b = physics::geometry::Sphere{0.8};
physics::math::Transform b_to_a{{0.6, 0.2, -0.1}, {}};
auto result = physics::geometry::epa_penetration(a, b, b_to_a);
if (result.geometry) {
    const auto& g = *result.geometry;
    // g.normal points in the positive direction to move B away from A.
    // All vectors, including both approximate witnesses, are A-local.
}
```

The pipeline validates options, calls GJK, builds a strict enclosing seed, expands
it, then reconstructs and validates witnesses. GJK `WithinTolerance` alone never
establishes penetration. Only a fully validated result has status `Penetrating`
and optional `PenetrationGeometry`; every other result has no geometry. For
separated distance and closest points, call the existing `gjk_distance` API.

`PenetrationOptions` embeds the existing public `GJKOptions` and translates plain
seed limits and EPA tolerances/budgets/capacities internally. Defaults remain
64 seed queries, 32 seed vertices, 64 seed faces, zero absolute depth tolerance,
1% relative depth tolerance, and 1024 EPA queries with 512/1024 vertex/face storage.
Seed limits are nonnegative and bounded by the fixed seed capacities. Limits
below four may produce seed `CapacityExceeded`; EPA allocated capacities must be
at least four and permit the constructor's index arithmetic. Zero query budgets
are valid exhaustion requests; negative budgets and nonfinite/negative tolerances
are invalid options. Validate all options even if GJK would subsequently separate.

The unit relative rotation and value-holding shape variant remain caller
contracts. Nonfinite transforms are handled by GJK as numerical failure. EPA
storage is allocated only after seed success and before numerical expansion;
separated queries allocate no workspace. Reconstruction uses only fixed-size
records and adds neither support queries nor heap allocations. Allocation
exceptions at workspace setup propagate; they are not geometric classifications.

`PenetrationStage` identifies `Input`, `GJK`, `Seed`, `Expansion`, or
`Reconstruction`. Status meanings are:

| Status | Meaning |
| --- | --- |
| `Penetrating` | Strict overlap and a converged, validated depth/witness contract, at Reconstruction. |
| `Separated` | GJK certified positive separation. |
| `NoEnclosingSeed` | Seed could not certify strict enclosure; not separation or contact classification. |
| `NoConvergence` | The identified stage exhausted its query budget, stalled, or could not resolve requested precision. |
| `CapacityExceeded` | Seed or expansion storage limit was reached. |
| `NumericalFailure` | Unreliable/unrepresentable arithmetic, or reconstruction inconsistency. |
| `InvalidOptions` | Public options rejected at Input. |
| `InvalidSeed` | Expansion rejected its supplied seed. |
| `InvalidStageContract` | An ineligible handoff, missing successful seed, or invalid translated expansion options. |

The last two statuses distinguish internal contract violations; the ordinary
public pipeline should not generate them from its trusted stage outputs. No
failed query carries a fallback normal, depth, or approximate contact geometry.

For the final triangle, reconstruction uses the unchanged barycentrics:
`point_a = sum(lambda_i*a_i)`, `point_b = sum(lambda_i*b_i)`, and
`w = sum(lambda_i*w_i)`. Coordinates are divided by their maximum component scale
before weighted sums and then rescaled. It checks finite consistent support
records, finite weights, unit weight sum and normal, positive face offset, and
agreement between witness subtraction, reconstructed Minkowski point, selected
closest point, and offset times normal. The dimensionless arithmetic allowance
is `32*double_epsilon` for these short sums and norm/rescaling operations. Tiny
negative weights within that allowance are retained, never clamped. Geometric
comparisons use the expansion's existing physical uncertainty plus this scaled
arithmetic allowance. Unrepresentable allowances and inconsistent results fail.

Witnesses are approximate convex combinations, not guaranteed exact surface
contacts on smooth shapes. They can lie slightly inside each shape. No surface
projection or manifold generation is performed. The normal is the outward normal
of `A - B`: **move B in its positive direction to separate B from A**.
World normal is `rotate(world_from_a.rotation, g.normal)`.

The four depth quantities have separate contracts:

| Field | Meaning |
| --- | --- |
| `estimated_depth` | Positive final face offset, paired with normal/witnesses; never the global interval midpoint. |
| `minimum_depth_lower_bound` | Strongest retained padded lower estimate of minimum translation depth. |
| `minimum_depth_upper_bound` | Best retained padded upper estimate across all queried directions. |
| `normal_separation_upper_bound` | Final padded support-plane distance along the returned normal; may exceed the historical upper bound. |

`uncertainty` reports the EPA allowance plus `32*epsilon*reconstruction_scale` in
physical length units. Witness difference agrees with `estimated_depth*normal`
within that allowance. Interval compatibility also uses uncertainty; the nominal
estimate is never clamped into historical bounds. Public output uncertainty does
not change the expansion's requested accuracy or convergence tests. Moving B
slightly farther than the directional bound, with numerical margin, provides a
separating plane under the same conservative double-precision model. Moving it
by the historical minimum-depth upper bound need not suffice in this normal.
These estimates do not provide a formal interval-arithmetic guarantee.

A reproducible box/capsule regression (box half extents `1.2,0.8,0.6`, capsule
radius `0.7`, half length `1.0`; transform fixed in the tests) converges in the
same 11 expansion queries as Step 3.3B. Its historical upper bound is about
`1.213768795`, whereas its final directional bound is about `1.214655151`.
The latter is retained directly from the final query; no extra support record or
query is needed. Independent projection formulas and OBB SAT confirm separation
after positive displacement beyond the directional bound with margin.

Tests cover controlled reconstruction features and malformed results, analytical
sphere/sphere, sphere/box and capsule cases, independent 15-axis box SAT including
containment and cross-edge minima, and 72 fixed-seed randomized overlaps across
all nine ordered shape pairs with independent references. They also verify shape
swapping for unique normals, common rigid-transform invariance, deterministic
outputs, scales `1e-100` through `1e100`, explicit stage failures, exact/near
contact without false success, and allocation-free reconstruction/separated paths.
The public test target needs no private include path; an external CMake client
can link only `physics_geometry` and use the public header.

The existing core's numerical and capacity limitations remain. In particular,
exact equal-sphere contact can exhaust seed candidate capacity; touching boxes
can return `NoEnclosingSeed`, and sphere/box contact can remain unresolved in
GJK. None is converted into a completed contact classification. Extremely shallow
overlap, large component ratios, cancellation, and accuracy below roundoff can
fail conservatively. Symmetric overlaps have nonunique normals and witnesses.
This stage adds no manifolds, response, or solver.

## Analytical contact geometry (Step 4.1)

`physics/geometry/contact.h` provides `generate_contact(a, b, b_to_a, contact_distance)`
through `physics_geometry`. It returns a single contact candidate for Sphere–Sphere,
Box–Sphere, or Sphere–Box. Other pairs return `UnsupportedPair`; no GJK or EPA
fallback is used. EPA's approximate witnesses can be inside smooth shapes, so
they do not automatically serve as exact surface anchors.

Each anchor is stored in its own shape's local frame, so it can be mapped using
that shape's pose without storing a duplicate world point. The normal is unit
and A-local; it points in the direction to move B to increase separation.
With `pB = transform_point(b_to_a, local_point_b)`, signed separation is
`dot(pB - local_point_a, normal_a)` up to floating-point roundoff. It distinguishes
positive gaps, touching, and negative overlap. The finite, nonnegative contact
distance defaults to zero; a larger value admits candidates with positive gaps
up to that distance. It does not loosen any numerical check. Only `Generated`
contains geometry; out-of-range gaps, unsupported pairs, invalid options, and
numerical failures have distinct statuses.

Sphere–Sphere uses the center direction, with A-local +X for coincident centers.
Box–Sphere clamps the sphere center to the box to find the exterior anchor.
When the center is inside or on the box, it selects a nearest exit face instead:
the required displacement is the distance to that face plus the sphere radius.
Ties prefer box-local X, then Y, then Z, and the positive face for a zero center
coordinate. Sphere–Box uses the same calculation in box space, swaps the local
anchors, and rotates and reverses the normal into sphere space.

This query depends only on shapes and a relative pose. It does not build a
contact manifold, mutate a rigid body, or implement collision response or a solver.

When starting from two world poses, compute the relative pose before generating
contact geometry:

```cpp
const auto b_to_a = physics::math::relative_transform(world_from_a, world_from_b);
const auto contact = physics::geometry::generate_contact(a, b, b_to_a);
```

This subtracts the world positions before rotating their difference into A-local
space. Compared with computing `inverse(world_from_a) * world_from_b` separately,
it avoids cancellation between large rotated translations. It cannot recover
precision already lost when the world positions were stored as doubles.

## Single-contact normal impulse (Step 4.2)

Link `physics_response` and include `physics/response/normal_impulse.h`.
`apply_normal_contact_impulse(a, b, contact)` bridges Geometry and Dynamics
without changing either library. Supply fresh contact geometry for the current
body poses. The normal is A-local and points in the direction to push B.
Each anchor is local to its own body, with the shape origin at its center of mass.
The function rotates these vectors into world space and reconstructs signed
separation using the difference between the body positions. The consistency
check detects a stale gap beyond roundoff without scaling the tolerance by the
distance from the world origin. It cannot verify that the anchors still identify
the intended surface features: tangential movement can leave the gap unchanged.

For a closing contact with no positive gap, the impulse magnitude is
`-vn / kn`, where `vn` is B's contact-point normal velocity relative to A.
Point velocities include `omega × r`, and inverse effective mass `kn` includes
both inverse masses and the two rotational terms `(r × n) · I_inv (r × n)`.
A receives the negative normal impulse and B the positive one. Static bodies
contribute zero point velocity even if their stored velocities are nonzero.

`Applied` reports a positive impulse and updates only dynamic linear and angular
velocities, after validating both candidate updates. Other results report zero
impulse and leave both bodies unchanged: `NoImpulse` for a positive current
gap, nonclosing motion, or two static bodies; `InvalidInput` for a violated
input contract; and `NumericalFailure` for unrepresentable calculations.
Poses, mass properties, and accumulated forces and torques are never changed.

This response is frictionless and non-restitutive. It does not correct
penetration, handle speculative contacts, solve multiple contacts, provide
stable stacking, or run an integrated collision simulation loop.
