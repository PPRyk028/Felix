#include "physics/coupling/rigid_soft_network.h"
#include "coupling_kernel.h"
#include "physics/coupling/rigid_soft_coupler.h"

#include "softbody/fem_kernel.h"

#include "physics/dynamics/rigid_body.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace physics::coupling {

namespace {
using namespace detail;
using dynamics::RigidBody;
using Id = std::size_t;
constexpr Id none = std::numeric_limits<Id>::max();

Id checked_add(Id a, Id b) {
    if (b > none - a) throw std::length_error("network capacity");
    return a + b;
}
Id checked_mul(Id a, Id b) {
    if (a && b > none / a) throw std::length_error("network capacity");
    return a * b;
}
struct Node {
    bool free = false;
    Mat3 inertia = Mat3::zero(), factor = Mat3::zero();
    Vec3 applied{}, predictor{}, displacement{}, residual{}, product{};
    Vec3 direction{}, cg_r{}, cg_z{}, cg_p{}, change{}, rounded{};
};

struct ElementWork {
    Mat3 entry{};
    Strain strain{};
    Matrix9 projected{};
};

struct Scale {
    double baseline = 0, incident = 0, error = 0, tolerance = 0, initial = 0, cg_target = 0;
};
// Normal points away from minus (rigid-soft obstacle or pair body A) and toward plus (soft nodes,
// rigid-plane body, or pair body B): positive normal force pushes soft nodes and plus along +normal.
struct Contact : Row {
    Id minus = none, plus = none, plane = none;
    bool rot_minus = false, rot_plus = false;
    Vec3 plus_arm{};
    double mu = 0;
};
struct Frame {
    std::vector<Contact> storage;
    Id count = 0;
    bool contact = false;
    std::span<Contact> rows() { return {storage.data(), count}; }
    std::span<const Contact> rows() const { return {storage.data(), count}; }
    Contact& append() {
        auto& r = storage[count++];
        r = {};
        return r;
    }
};
double mix(double a, double b) { return a == b ? a : std::sqrt(a) * std::sqrt(b); }
double angular_compliance(const RigidBody& r, Vec3 normal) {
    if (r.mass_properties.is_static()) return 0;
    auto v = rotate(conjugate(r.orientation), normal);
    double x = v.x * v.x, y = v.y * v.y, z = v.z * v.z;
    return dot(r.mass_properties.local_inverse_inertia_diagonal(), {y + z, z + x, x + y});
}
bool transfer(const Frame& old, Frame& fresh) {
    bool settled = true;
    for (const auto& r : old.rows()) {
        if (!r.lambda) continue;
        auto key = [&](const Contact& v) {
            return r.minus == v.minus && r.plus == v.plus && r.plane == v.plane && same_key(r, v);
        };
        if (std::ranges::count_if(old.rows(), key) != 1 || std::ranges::count_if(fresh.rows(), key) != 1) {
            settled = false;
            continue;
        }
        std::ranges::find_if(fresh.rows(), key)->lambda = r.lambda;
    }
    return settled;
}

Transform transform(const RigidBody& r) { return {r.position, r.orientation}; }
double area(Vec3 h, Id i) {
    auto e = coordinates(h);
    return e[(i + 1) % 3] * e[(i + 2) % 3];
}
struct Axis {
    enum Feature { FaceA, FaceB, Edge } feature = FaceA;
    Id first = 0, second = 0;
    Vec3 normal{};
    double gap = -std::numeric_limits<double>::infinity();
};
struct Sat {
    Axis best_face, edge;
    double largest = -std::numeric_limits<double>::infinity(), tolerance = 0;
};
// The separating distance uses all axes, independently of the choice of
// reference face. Nearly parallel edge axes cannot define reliable witnesses.
Status sat(Vec3 a, Vec3 b, Transform t, bool static_b, Sat& out) {
    const double scale = std::max({magnitude(a), magnitude(b), magnitude(t.translation)});
    const double tol = out.tolerance = roundoff * scale;
    std::array<Axis, 15> valid;
    Id size = 0;
    Axis fa, fb, fe;
    double uncertain = fe.gap;
    auto test = [&](Axis::Feature f, Id i, Id j, Vec3 raw, Axis& best) {
        const double size_raw = magnitude(raw);
        if (size_raw == 0) return true;
        auto n = raw / length(raw);
        double center = dot(t.translation, n);
        double gap = std::abs(center) - dot(a, absolute(n)) - dot(b, absolute(rotate(conjugate(t.rotation), n)));
        if (!std::isfinite(gap)) return false;
        out.largest = std::max(out.largest, gap);
        if (size_raw <= roundoff) {
            uncertain = std::max(uncertain, gap);
            return true;
        }
        if (center < 0 || (center == 0 && f == Axis::FaceB)) n = -n;
        Axis candidate{f, i, j, n, gap};
        valid[size++] = candidate;
        if (gap > best.gap) best = candidate;
        return true;
    };
    for (Id j = 0; j < 3; ++j) {
        auto v = rotate(t.rotation, axes[j]);
        if (!test(Axis::FaceA, j, 0, axes[j], fa) || !test(Axis::FaceB, j, 0, v, fb))
            return Status::NumericalFailure;
        for (Id i = 0; i < 3; ++i)
            if (!test(Axis::Edge, i, j, cross(axes[i], v), fe)) return Status::NumericalFailure;
    }
    if (out.largest <= 0) {
        if (uncertain > std::max({fa.gap, fb.gap, fe.gap}) + tol) return Status::IndeterminateGeometry;
        for (Id i = 0; i < size; ++i)
            if (out.largest - valid[i].gap <= tol)
                for (Id j = 0; j < i; ++j)
                    if (out.largest - valid[j].gap <= tol && dot(valid[i].normal, valid[j].normal) < .95)
                        return Status::IndeterminateGeometry;
    }
    double diff = area(b, fb.first) - area(a, fa.first);
    bool prefer_b = diff < -tol * scale || (std::abs(diff) <= tol * scale && static_b);
    out.best_face = fb.gap > fa.gap + tol || (std::abs(fb.gap - fa.gap) <= tol && prefer_b) ? fb : fa;
    out.edge = fe;
    return Status::Stepped;
}
struct Witness {
    Vec3 a{}, b{};
    double gap = 0;
    Id key = 0;
};
struct Patch {
    Vec3 normal{};
    std::array<Witness, 8> points{};
    Id count = 0;
    Kind kind = Kind::Corner;
};
// Assign the constrained coordinate exactly, even after interpolation
// across a face much wider than the clipping window.
double& coordinate(Vec3& p, Id i) { return i == 0 ? p.x : i == 1 ? p.y : p.z; }
struct Vertex {
    Vec3 ref, inc;
};
struct Polygon {
    std::array<Vertex, 16> vertices;
    Id count = 0;
    bool clip(Id i, double sign, double limit, double tol) {
        Polygon next;
        auto append = [&](Vertex v) {
            if (next.count && magnitude(next.vertices[next.count - 1].ref - v.ref) <= tol) return true;
            if (next.count == next.vertices.size()) return false;
            next.vertices[next.count++] = v;
            return true;
        };
        auto n = sign * axes[i];
        for (Id k = 0; k < count; ++k) {
            auto p = vertices[(k + count - 1) % count], q = vertices[k];
            auto d = dot(p.ref, n) - limit, e = dot(q.ref, n) - limit;
            if ((d < -tol && e > tol) || (d > tol && e < -tol)) {
                double scale = std::max(std::abs(d), std::abs(e));
                double t = (d / scale) / (d / scale - e / scale);
                Vertex v{p.ref + t * (q.ref - p.ref), p.inc + t * (q.inc - p.inc)};
                coordinate(v.ref, i) = sign * limit;
                if (!append(v)) return false;
            }
            if (e <= tol) {
                if (e > 0) coordinate(q.ref, i) = sign * limit;
                if (!append(q)) return false;
            }
        }
        if (next.count > 1 && magnitude(next.vertices[0].ref - next.vertices[next.count - 1].ref) <= tol)
            --next.count;
        *this = next;
        return true;
    }
};
Id mask(Vec3 p, Vec3 h, Id face, double tol) {
    Id bits = 0;
    for (Id i = 0; i < 3; ++i)
        if (i != face) {
            double x = coordinates(p)[i], e = coordinates(h)[i];
            bits = 4 * bits + 2 * Id(std::abs(x - e) <= tol) + Id(std::abs(x + e) <= tol);
        }
    return bits;
}
Vec3 support_edge(Vec3 half, Id direction, Vec3 n) {
    Vec3 p{};
    for (Id i = 0; i < 3; ++i)
        if (i != direction) p = p + std::copysign(coordinates(half)[i], dot(n, axes[i])) * axes[i];
    return p;
}
Status box_patch(Vec3 a, Vec3 b, Transform t, bool static_b, double band, Patch& patch) {
    Sat query;
    auto status = sat(a, b, t, static_b, query);
    if (status != Status::Stepped || query.largest > band) return status;
    auto miss = query.largest > 0 ? Status::Stepped : Status::IndeterminateGeometry;
    auto edge_patch = [&] {
        const auto& axis = query.edge;
        auto n = patch.normal = axis.normal;
        Id face = axis.first;
        Id j = axis.second;
        Vec3 da = axes[face], db = rotate(t.rotation, axes[j]), v = cross(da, db);
        double denom = dot(v, v);
        if (denom <= roundoff * roundoff) return Status::IndeterminateGeometry;
        Vec3 la = support_edge(a, face, n), lb = support_edge(b, j, rotate(conjugate(t.rotation), -n));
        auto delta = transform_point(t, lb) - la;
        double pa = dot(cross(delta, db), v) / denom, pb = dot(cross(delta, da), v) / denom;
        double ea = coordinates(a)[face], eb = coordinates(b)[j];
        if (std::abs(pa) > ea + roundoff * ea || std::abs(pb) > eb + roundoff * eb) return miss;
        la = la + std::clamp(pa, -ea, ea) * da;
        lb = lb + std::clamp(pb, -eb, eb) * axes[j];
        auto diff = transform_point(t, lb) - la;
        double gap = dot(diff, n);
        if (!(magnitude(diff - gap * n) <= 8 * query.tolerance)) return Status::IndeterminateGeometry;
        if (gap <= band) {
            patch.kind = Kind::Edge;
            patch.points[patch.count++] = {la, lb, gap, 1024 + face * 8 + j};
        }
        return Status::Stepped;
    };
    // A slight pitch can make an almost face-normal edge axis win SAT.
    // Preserve the lateral support polygon unless the edge is distinct.
    const auto& axis = query.best_face;
    const auto& edge = query.edge;
    const bool edge_wins = edge.gap > axis.gap + query.tolerance;
    if (edge_wins && (dot(edge.normal, axis.normal) < .95 || edge.gap > axis.gap + std::max(band, query.tolerance)))
        return edge_patch();
    auto n = patch.normal = axis.normal;
    Id face = axis.first;
    // Clip only the lateral prism. Keep even the lifted vertices so the
    // projected update can retract their transferred multipliers.
    bool swap = axis.feature == Axis::FaceB;
    auto map = swap ? inverse(t) : t;
    Vec3 ref = swap ? b : a, inc = swap ? a : b;
    double sign = std::copysign(1., dot(swap ? rotate(map.rotation, -n) : n, axes[face]));
    Vec3 rn = sign * axes[face], local = rotate(conjugate(map.rotation), rn);
    auto scores = coordinates(absolute(local));
    Id id = 0;
    for (Id i = 1; i < 3; ++i)
        if (scores[i] > scores[id] + roundoff ||
            (std::abs(scores[i] - scores[id]) <= roundoff && area(inc, i) < area(inc, id)))
            id = i;
    Polygon poly;
    auto h = coordinates(inc);
    Vec3 center = -std::copysign(h[id], dot(local, axes[id])) * axes[id];
    Id u = (id + 1) % 3, v = (id + 2) % 3;
    for (Id k : {0u, 1u, 3u, 2u}) {
        Vec3 p = center + ((k & 1) ? h[u] : -h[u]) * axes[u] + ((k & 2) ? h[v] : -h[v]) * axes[v];
        poly.vertices[poly.count++] = {transform_point(map, p), p};
    }
    double tol = roundoff * std::max(magnitude(a), magnitude(b));
    for (Id i = 0; i < 3; ++i)
        if (i != face)
            for (double s : {1., -1.})
                if (!poly.clip(i, s, coordinates(ref)[i], tol)) return Status::IndeterminateGeometry;
    if (!poly.count) return edge_wins ? edge_patch() : miss;
    if (poly.count > patch.points.size()) return miss;
    Vec3 mean{};
    for (Id i = 0; i < poly.count; ++i) mean = mean + poly.vertices[i].ref / double(poly.count);
    auto order = [&](Vertex p) {
        double x = dot(p.ref - mean, axes[(face + 1) % 3]), y = dot(p.ref - mean, axes[(face + 2) % 3]);
        return std::array{std::atan2(y, x), x, y};
    };
    std::sort(poly.vertices.begin(), poly.vertices.begin() + poly.count,
              [&](Vertex p, Vertex q) { return order(p) < order(q); });
    double closest = std::numeric_limits<double>::infinity();
    for (Id i = 0; i < poly.count; ++i) {
        auto p = poly.vertices[i];
        double gap = dot(p.ref, rn) - coordinates(ref)[face];
        coordinate(p.ref, face) = sign * coordinates(ref)[face];
        auto la = swap ? p.inc : p.ref, lb = swap ? p.ref : p.inc;
        if (maximum(absolute(la) - a) > 2 * tol || maximum(absolute(lb) - b) > 2 * tol ||
            !(magnitude(transform_point(t, lb) - la - gap * n) <= 8 * query.tolerance))
            return Status::IndeterminateGeometry;
        Id key = 256 * (9 * Id(swap) + 3 * face + id) + 16 * mask(p.ref, ref, face, 2 * tol) +
                 mask(p.inc, inc, id, 2 * tol);
        patch.points[patch.count++] = {la, lb, gap, key};
        closest = std::min(closest, gap);
    }
    if (closest > band) {
        patch.count = 0;
        if (edge_wins) return edge_patch();
    }
    return Status::Stepped;
}

Status sphere_box(Vec3 h, Vec3 c, double radius, double band, Patch& patch) {
    Vec3 q{std::clamp(c.x, -h.x, h.x), std::clamp(c.y, -h.y, h.y), std::clamp(c.z, -h.z, h.z)};
    Vec3 delta = c - q, ex = absolute(c) - h;
    double d = length(delta), tol = roundoff * std::max(magnitude(h), radius);
    if (!std::isfinite(d)) return Status::NumericalFailure;
    double gap = d - radius;
    if (gap > band) return Status::Stepped;
    if (d > tol)
        patch.normal = delta / d;
    else {
        auto e = coordinates(ex);
        Id i = std::max_element(e.begin(), e.end()) - e.begin();
        // Within roundoff of the surface, any multi-face edge/corner tie or shallow buried tie is indeterminate.
        if (e[i] > 0) {
            if (std::ranges::count_if(e, [&](double x) { return x >= -tol; }) > 1)
                return Status::IndeterminateGeometry;
        } else {
            for (Id j = 0; j < 3; ++j)
                if (j != i && e[i] - e[j] <= tol) return Status::IndeterminateGeometry;
            if (std::abs(coordinates(c)[i]) <= roundoff * coordinates(h)[i]) return Status::IndeterminateGeometry;
            gap = e[i] - radius;
        }
        patch.normal = std::copysign(1., coordinates(c)[i]) * axes[i];
        coordinate(q, i) = std::copysign(coordinates(h)[i], coordinates(c)[i]);
    }
    patch.points[patch.count++] = {q, {}, gap, 0};
    patch.kind = Kind::Sphere;
    return Status::Stepped;
}
} // namespace

struct RigidSoftNetwork::Workspace {
    Mesh mesh;
    Vec3 gravity{};
    Id capacity = 0;
    std::vector<CoupledRigidBody> bodies;
    std::vector<RigidPlane> planes;
    std::vector<Node> nodes;
    std::vector<Scale> scales;
    std::vector<ElementWork> elements;
    std::vector<Solid> solids;
    std::vector<Vec3> positions, velocities, saved_forces;
    std::vector<RigidBody> trial;
    Geometry single_rigid_soft;
    std::vector<CornerExit> corner_exits;
    Frame entry, fresh;
    struct Solver;

    // Grow scratch first. Partial scratch growth on failure is invisible and
    // cannot shrink storage still needed by the previous registration.
    void prepare(Id n, Id p, Id soft_planes) {
        const Id vertices = mesh.rest.size();
        const Id pairs = n < 2 ? 0 : n % 2 ? checked_mul(n, (n - 1) / 2) : checked_mul(n / 2, n - 1);
        const Id rows = checked_add(
            checked_add(checked_mul(vertices, soft_planes), checked_mul(n, single_rigid_soft.storage.size())),
            checked_add(checked_mul(8, pairs), checked_mul(8, checked_mul(n, p))));
        const Id slots = checked_add(vertices, checked_mul(2, n));
        nodes.resize(std::max(slots, nodes.size()));
        scales.resize(std::max(checked_add(n, 1), scales.size()));
        trial.resize(std::max(n, trial.size()));
        entry.storage.resize(std::max(rows, entry.storage.size()));
        fresh.storage.resize(std::max(rows, fresh.storage.size()));
    }
};

RigidSoftNetworkCreateResult create_rigid_soft_network(const SoftBody& soft, Id capacity) try {
    using Code = RigidSoftNetworkCreateStatus;
    if (!soft.node_count() || !soft.element_count()) return {Code::InvalidMesh};
    auto w = std::make_unique<RigidSoftNetwork::Workspace>();
    switch (prepare_mesh(w->mesh, soft)) {
    case CreateStatus::InvalidMesh:
        return {Code::InvalidMesh};
    case CreateStatus::NonconformingMesh:
        return {Code::NonconformingMesh};
    case CreateStatus::NumericalFailure:
        return {};
    case CreateStatus::Created:
        break;
    }
    const Id bound = prepare_box_boundary(w->mesh);
    if (w->mesh.box_manifold_boundary) w->corner_exits.resize(w->mesh.boundary.size());
    w->single_rigid_soft.storage.resize(std::max(bound, w->mesh.boundary.size()));
    w->capacity = std::max(capacity, soft.plane_count());
    w->prepare(0, 0, w->capacity);
    w->elements.resize(soft.element_count());
    w->solids.resize(soft.element_count());
    for (auto v : {&w->positions, &w->velocities, &w->saved_forces}) v->resize(soft.node_count());
    return {Code::Created, RigidSoftNetwork(std::move(w))};
} catch (const std::bad_alloc&) {
    return {};
} catch (const std::length_error&) {
    return {};
}

RigidSoftNetwork::RigidSoftNetwork(std::unique_ptr<Workspace> workspace) noexcept
    : workspace_(std::move(workspace)) {}
RigidSoftNetwork::~RigidSoftNetwork() = default;
RigidSoftNetwork::RigidSoftNetwork(RigidSoftNetwork&&) noexcept = default;
RigidSoftNetwork& RigidSoftNetwork::operator=(RigidSoftNetwork&&) noexcept = default;
RigidSoftNetwork::RigidSoftNetwork(const RigidSoftNetwork& other)
    : workspace_(other.workspace_ ? std::make_unique<Workspace>(*other.workspace_) : nullptr) {}
RigidSoftNetwork& RigidSoftNetwork::operator=(const RigidSoftNetwork& other) {
    if (this != &other) workspace_ = other.workspace_ ? std::make_unique<Workspace>(*other.workspace_) : nullptr;
    return *this;
}

std::size_t RigidSoftNetwork::node_count() const noexcept { return workspace_ ? workspace_->mesh.rest.size() : 0; }
std::size_t RigidSoftNetwork::element_count() const noexcept {
    return workspace_ ? workspace_->mesh.tets.size() : 0;
}
std::size_t RigidSoftNetwork::boundary_triangle_count() const noexcept {
    return workspace_ ? workspace_->mesh.boundary.size() : 0;
}

Vec3 RigidSoftNetwork::rigid_gravity() const noexcept { return workspace_ ? workspace_->gravity : Vec3{}; }
void RigidSoftNetwork::set_rigid_gravity(Vec3 g) noexcept {
    if (workspace_) workspace_->gravity = g;
}
Id RigidSoftNetwork::soft_plane_capacity() const noexcept { return workspace_ ? workspace_->capacity : 0; }
bool RigidSoftNetwork::reserve_soft_planes(Id n) try {
    if (!workspace_) return false;
    auto& w = *workspace_;
    if (n > w.capacity) {
        w.prepare(w.bodies.size(), w.planes.size(), n);
        w.capacity = n;
    }
    return true;
} catch (const std::bad_alloc&) {
    return false;
} catch (const std::length_error&) {
    return false;
}
std::optional<Id> RigidSoftNetwork::add_rigid_body(const CoupledRigidBody& r) try {
    if (!workspace_) return {};
    auto& w = *workspace_;
    Id i = w.bodies.size();
    w.prepare(checked_add(i, 1), w.planes.size(), w.capacity);
    w.bodies.push_back(r);
    return i;
} catch (const std::bad_alloc&) {
    return {};
} catch (const std::length_error&) {
    return {};
}
void RigidSoftNetwork::clear_rigid_bodies() noexcept {
    if (workspace_) workspace_->bodies.clear();
}
Id RigidSoftNetwork::rigid_body_count() const noexcept { return rigid_bodies().size(); }
std::span<CoupledRigidBody> RigidSoftNetwork::rigid_bodies() noexcept {
    if (!workspace_) return {};
    return workspace_->bodies;
}
std::span<const CoupledRigidBody> RigidSoftNetwork::rigid_bodies() const noexcept {
    if (!workspace_) return {};
    return workspace_->bodies;
}
CoupledRigidBody& RigidSoftNetwork::rigid_body(Id i) {
    if (i >= rigid_body_count()) throw std::out_of_range("rigid body");
    return workspace_->bodies[i];
}
const CoupledRigidBody& RigidSoftNetwork::rigid_body(Id i) const {
    if (i >= rigid_body_count()) throw std::out_of_range("rigid body");
    return workspace_->bodies[i];
}
bool RigidSoftNetwork::add_rigid_plane(const RigidPlane& plane) try {
    if (!workspace_ || !finite(plane.point) || !(std::abs(length_squared(plane.normal) - 1) <= roundoff) ||
        !nonnegative(plane.friction))
        return false;
    auto& w = *workspace_;
    w.prepare(w.bodies.size(), checked_add(w.planes.size(), 1), w.capacity);
    w.planes.push_back(plane);
    return true;
} catch (const std::bad_alloc&) {
    return false;
} catch (const std::length_error&) {
    return false;
}
void RigidSoftNetwork::clear_rigid_planes() noexcept {
    if (workspace_) workspace_->planes.clear();
}
Id RigidSoftNetwork::rigid_plane_count() const noexcept { return rigid_planes().size(); }
std::span<const RigidPlane> RigidSoftNetwork::rigid_planes() const noexcept {
    if (!workspace_) return {};
    return workspace_->planes;
}

struct RigidSoftNetwork::Workspace::Solver {
    Workspace& w;
    SoftBody& soft;
    const RigidSoftStepOptions& opt;
    double dt;
    const Mesh& mesh = w.mesh;
    const Id count = w.bodies.size();
    // Setup checked both sizes. Ignore spare scratch after clear or failed growth.
    std::span<Node> nodes = std::span(w.nodes).first(mesh.rest.size() + 2 * count);
    std::span<Scale> scales = std::span(w.scales).first(count + 1);
    RigidSoftStepResult result{};
    double motion = 0, smoothing = dt * opt.friction_smoothing_velocity;
    Id translation(Id b) const { return mesh.rest.size() + 2 * b; }
    Node& linear(Id b) const { return nodes[translation(b)]; }
    Node& angular(Id b) const { return nodes[translation(b) + 1]; }
    const geometry::Box* box(Id b) const { return std::get_if<geometry::Box>(&w.bodies[b].shape); }
    double characteristic_length(Id b) const {
        if (auto shape = box(b)) return magnitude(shape->half_extents());
        return std::get<geometry::Sphere>(w.bodies[b].shape).radius();
    }
    Vec3 relative_translation(const Contact& r, Vec3 Node::* f) const {
        Vec3 v{};
        if (r.minus != none) v = -(linear(r.minus).*f);
        if (r.plus != none) v = v + linear(r.plus).*f;
        for (Id i = 0; i < r.arity; ++i) v = v + r.weights[i] * (nodes[r.ids[i]].*f);
        return v;
    }
    Vec3 relative_normal(const Contact& r, Vec3 Node::* f) const {
        auto v = relative_translation(r, f);
        if (r.rot_minus) v = v - cross(angular(r.minus).*f, r.arm);
        if (r.rot_plus) v = v + cross(angular(r.plus).*f, r.plus_arm);
        return v;
    }
    Vec3 slip(const Contact& r, Vec3 Node::* f) const {
        auto v = relative_translation(r, f);
        if (r.minus != none) v = v - cross(angular(r.minus).*f, r.arm);
        if (r.plus != none) v = v + cross(angular(r.plus).*f, r.plus_arm);
        return tangent(v, r.normal);
    }
    void scatter_translation(const Contact& r, Vec3 v, Vec3 Node::* f) {
        for (Id i = 0; i < r.arity; ++i) {
            auto& n = nodes[r.ids[i]];
            if (n.free) n.*f = n.*f + r.weights[i] * v;
        }
        if (r.minus != none && linear(r.minus).free) linear(r.minus).*f = linear(r.minus).*f - v;
        if (r.plus != none && linear(r.plus).free) linear(r.plus).*f = linear(r.plus).*f + v;
    }
    void scatter_normal(const Contact& r, Vec3 v, Vec3 Node::* f) {
        scatter_translation(r, v, f);
        if (r.rot_minus && angular(r.minus).free) angular(r.minus).*f = angular(r.minus).*f - cross(r.arm, v);
        if (r.rot_plus && angular(r.plus).free) angular(r.plus).*f = angular(r.plus).*f + cross(r.plus_arm, v);
    }
    void scatter_tangent(const Contact& r, Vec3 v, Vec3 Node::* f) {
        scatter_translation(r, v, f);
        if (r.minus != none && angular(r.minus).free) angular(r.minus).*f = angular(r.minus).*f - cross(r.arm, v);
        if (r.plus != none && angular(r.plus).free) angular(r.plus).*f = angular(r.plus).*f + cross(r.plus_arm, v);
    }
    Mat3 gradient(std::size_t e, Vec3 Node::* field) const {
        const auto& t = mesh.tets[e];
        const Vec3 a = nodes[t[0]].*field;
        return columns((nodes[t[1]].*field) - a, (nodes[t[2]].*field) - a, (nodes[t[3]].*field) - a) *
               mesh.elements[e].inverse;
    }
    double dot_fields(Vec3 Node::* lhs, Vec3 Node::* rhs) const {
        double d = 0;
        for (const auto& n : nodes) d += dot(n.*lhs, n.*rhs);
        return d;
    }

    bool initialize() {
        const double dt2 = dt * dt;

        std::ranges::fill(scales, Scale{});
        double& applied = scales[0].baseline;
        for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
            auto& n = nodes[i];
            n = {};
            n.free = mesh.pinned[i] == 0;
            if (!n.free) continue;
            const double mass = mesh.masses[i];
            n.inertia = diagonal(mass / dt2);
            n.applied = mass * soft.gravity() + soft.forces()[i];
            n.predictor = dt * soft.velocities()[i] + dt2 * (soft.gravity() + soft.forces()[i] / mass);
            if (!positive(n.inertia(0, 0)) || !finite(n.predictor) || !finite(n.applied)) return false;
            applied = std::max(applied, magnitude(n.applied));
            motion = std::max(motion, length(n.predictor));
        }

        for (Id i = 0; i < count; ++i) {
            auto& x = linear(i);
            auto& a = angular(i);
            x = {};
            a = {};
            const auto& rigid = w.bodies[i].body;
            if (rigid.mass_properties.is_static()) continue;
            x.free = a.free = true;
            x.inertia = diagonal(rigid.mass_properties.mass() / dt2);
            a.inertia = divide(dynamics::world_inertia(rigid), dt2);
            x.applied = rigid.mass_properties.mass() * w.gravity + rigid.accumulated_force;
            a.applied = rigid.accumulated_torque;
            x.predictor = dt * rigid.linear_velocity + dt2 * (w.gravity + dynamics::linear_acceleration(rigid));
            a.predictor = dt * rigid.angular_velocity + dt2 * dynamics::angular_acceleration(rigid);
            if (!positive(x.inertia(0, 0)) || !finite(x.applied) || !finite(a.inertia) || !finite(x.predictor) ||
                !finite(a.predictor))
                return false;

            scales[i + 1].baseline =
                std::max(magnitude(x.applied), magnitude(a.applied) / characteristic_length(i));
        }
        return true;
    }

    Status poly_pair(Frame& g, Id i, Id j, const RigidBody& a, const RigidBody& b, double band) {
        const auto* ha = box(i);
        const auto* hb = box(j);
        // Canonicalize the mixed pair before computing even the interpolation.
        bool reverse = !ha;
        auto& first = reverse ? b : a;
        auto& second = reverse ? a : b;
        auto t = relative_transform(transform(first), transform(second));
        Patch patch;
        bool both = ha && hb;
        double radius = both ? 0 : characteristic_length(reverse ? i : j);
        auto status = both ? box_patch(ha->half_extents(), hb->half_extents(), t, !linear(j).free, band, patch)
                           : sphere_box((reverse ? hb : ha)->half_extents(), t.translation, radius, band, patch);
        if (status != Status::Stepped || !patch.count) return status;
        Vec3 normal = rotate(first.orientation, patch.normal);
        double ca = angular_compliance(first, normal), cb = angular_compliance(second, normal);
        if (!std::isfinite(ca + cb)) return Status::NumericalFailure;
        double theta = ca + cb > 0 ? cb / (ca + cb) : .5;
        for (Id k = 0; k < patch.count; ++k) {
            auto& p = patch.points[k];
            Vec3 pa = transform_point(transform(first), p.a);
            Vec3 pb = both ? transform_point(transform(second), p.b) : second.position - radius * normal;
            Vec3 q = pa + theta * (pb - pa);
            if (g.count == g.storage.size()) return Status::NumericalFailure;
            auto& r = g.append();
            r.minus = i;
            r.plus = j;
            r.rot_minus = ha != nullptr;
            r.rot_plus = hb != nullptr;
            r.arm = q - a.position;
            r.plus_arm = q - b.position;
            r.normal = reverse ? -normal : normal;
            r.mu = mix(w.bodies[i].rigid_friction, w.bodies[j].rigid_friction);
            r.kind = patch.kind;
            r.subfeature = p.key;
            r.gap = p.gap;
        }
        return Status::Stepped;
    }
    Status assemble(Frame& g, bool published) {
        g.count = 0;
        g.contact = false;
        std::span<const Vec3> x = published ? std::span<const Vec3>(w.positions) : soft.positions();
        auto pose = [&](Id i) -> const RigidBody& { return published ? w.trial[i] : w.bodies[i].body; };
        for (Id p = 0; p < soft.plane_count(); ++p) {
            const auto& plane = soft.planes()[p];
            for (Id i = 0; i < x.size(); ++i) {
                if (g.count == g.storage.size()) return Status::NumericalFailure;
                auto& r = g.append();
                r.plane = p;
                r.arity = 1;
                r.ids[0] = i;
                r.weights[0] = 1;
                r.normal = plane.normal;
                r.gap = dot(x[i] - plane.point, r.normal);
                r.mu = plane.friction;
                if (mesh.pinned[i] && r.gap < -opt.gap_tolerance) return Status::InvalidInput;
            }
        }
        for (Id i = 0; i < count; ++i) {
            const auto& a = pose(i);
            const auto* shape = box(i);
            double ra = characteristic_length(i);
            const auto band = std::max(16 * opt.gap_tolerance + roundoff * (mesh.length_scale + ra),
                                       std::min(.25 * (shape ? minimum(shape->half_extents()) : ra),
                                                motion + length(linear(i).predictor)));
            // Each rigid-soft query overwrites shared w.solids with valid tet scales, determinants, and normals
            // for snapshot x; certify_published() relies on the last query executed over w.positions.
            auto status = shape ? assemble_box({mesh, w.solids, x, a, shape->half_extents()}, band, w.corner_exits,
                                               w.single_rigid_soft)
                                : assemble_sphere(mesh, w.solids, x, a.position, ra, band, w.single_rigid_soft);
            if (status != Status::Stepped) return status;
            for (const auto& row : w.single_rigid_soft.rows()) {
                if (g.count == g.storage.size()) return Status::NumericalFailure;
                auto& r = g.append();
                static_cast<Row&>(r) = row;
                r.minus = i;
                r.rot_minus = shape != nullptr;
                r.mu = w.bodies[i].soft_friction;
            }
            if (linear(i).free)
                for (Id p = 0; p < w.planes.size(); ++p) {
                    const auto& plane = w.planes[p];
                    for (Id k = 0; k < (shape ? 8u : 1u); ++k) {
                        if (g.count == g.storage.size()) return Status::NumericalFailure;
                        auto& r = g.append();
                        r.plus = i;
                        r.plane = p;
                        r.normal = plane.normal;
                        if (shape) {
                            r.kind = Kind::Corner;
                            r.subfeature = k;
                            r.rot_plus = true;
                            r.plus_arm = rotate(a.orientation, corner(shape->half_extents(), k));
                            r.gap = dot(a.position + r.plus_arm - plane.point, r.normal);
                        } else {
                            r.gap = dot(a.position - plane.point, r.normal) - ra;
                            r.plus_arm = -ra * r.normal;
                        }
                        r.mu = mix(w.bodies[i].rigid_friction, plane.friction);
                    }
                }
            for (Id j = i + 1; j < count; ++j) {
                if (!linear(i).free && !linear(j).free) continue;
                const auto& b = pose(j);
                if (shape || box(j)) {
                    auto travel = [&](Id k) {
                        return length(linear(k).predictor) +
                               characteristic_length(k) * length(angular(k).predictor);
                    };
                    double proximity = std::max(16 * opt.gap_tolerance + roundoff * (ra + characteristic_length(j)),
                                                travel(i) + travel(j));
                    auto pair_status = poly_pair(g, i, j, a, b, proximity);
                    if (pair_status != Status::Stepped) return pair_status;
                    continue;
                }
                Vec3 delta = b.position - a.position;
                double rb = characteristic_length(j), distance = length(delta), sum = ra + rb;
                if (!std::isfinite(distance) || !positive(sum)) return Status::NumericalFailure;
                if (distance <= roundoff * sum) return Status::IndeterminateGeometry;
                double gap = distance - sum;
                if (gap > std::max(16 * opt.gap_tolerance + roundoff * sum,
                                   length(linear(i).predictor) + length(linear(j).predictor)))
                    continue;
                // Both lever arms end at the same compliance-weighted point.
                // The normal is radial, so only tangential forces contribute spin.
                if (g.count == g.storage.size()) return Status::NumericalFailure;
                auto& r = g.append();
                r.minus = i;
                r.plus = j;
                r.normal = delta / distance;
                r.gap = gap;
                r.mu = mix(w.bodies[i].rigid_friction, w.bodies[j].rigid_friction);
                double ca = angular_compliance(a, r.normal), cb = angular_compliance(b, r.normal);
                if (!std::isfinite(ca + cb)) return Status::NumericalFailure;
                const double theta = ca + cb > 0 ? cb / (ca + cb) : .5;
                r.arm = (ra + theta * gap) * r.normal;
                r.plus_arm = -(rb + (1 - theta) * gap) * r.normal;
            }
        }
        for (auto& r : g.rows()) {
            if (!std::isfinite(r.gap) || !nonnegative(r.mu)) return Status::NumericalFailure;
            g.contact |= r.gap <= 0;
            bool movable = false;
            double c = 0;
            for (Id j = 0; j < r.arity; ++j) {
                Id i = r.ids[j];
                if (nodes[i].free) {
                    movable = true;
                    c += r.weights[j] * r.weights[j] / (nodes[i].inertia(0, 0) + mesh.stiffness[i]);
                }
            }
            for (auto b : {r.minus, r.plus})
                if (b != none && linear(b).free) {
                    movable = true;
                    auto& body = w.bodies[b].body;
                    double inverse = body.mass_properties.inverse_mass();
                    if (b == r.minus ? r.rot_minus : r.rot_plus) {
                        auto torque = cross(b == r.minus ? r.arm : r.plus_arm, r.normal);
                        inverse += dot(torque, dynamics::world_inverse_inertia(body) * torque);
                    }
                    c += dt * dt * inverse;
                }
            if (!movable) {
                if (r.gap < -opt.gap_tolerance) return Status::InvalidInput;
                continue;
            }
            if (!positive(c)) return Status::NumericalFailure;
            // Empirical gain for rotational normals: faster AL contraction
            // in heavy stacks trades against inner Newton-CG conditioning.
            r.penalty = (r.rot_minus || r.rot_plus ? 500 : 10) / c;
            r.offset = r.gap - dot(relative_normal(r, &Node::rounded), r.normal);
            if (!positive(r.penalty) || !std::isfinite(r.offset)) return Status::NumericalFailure;
        }
        return Status::Stepped;
    }
    double gap(const Contact& r) const { return r.offset + dot(relative_normal(r, &Node::displacement), r.normal); }
    // Slot zero covers free FEM nodes. Rigid slots combine linear force
    // and torque expressed as force at the body characteristic length.
    double norm(Id slot, Vec3 Node::* f) const {
        auto value = [&](const Node& n) {
            auto x = n.*f;
            return finite(x) ? magnitude(x) : std::numeric_limits<double>::infinity();
        };
        if (slot) {
            Id b = slot - 1;
            return std::max(value(linear(b)), value(angular(b)) / characteristic_length(b));
        }
        double v = 0;
        for (Id i = 0; i < mesh.rest.size(); ++i) v = std::max(v, value(nodes[i]));
        return v;
    }
    bool balanced(double factor) const {
        for (auto& s : scales)
            if (s.error > factor * s.tolerance) return false;
        return true;
    }
    enum class Residual { Augmented, Physical, Published };

    bool residual(std::span<const Contact> rows, Residual mode) {
        const bool published = mode == Residual::Published;
        const auto field = published ? &Node::rounded : &Node::displacement;
        if (!published) {
            for (auto& n : nodes) n.residual = n.inertia * (n.displacement - n.predictor);
        } else {
            for (std::size_t i = 0; i < mesh.rest.size(); ++i)
                if (nodes[i].free)
                    nodes[i].residual =
                        (mesh.masses[i] / dt) * (w.velocities[i] - soft.velocities()[i]) - nodes[i].applied;

            for (Id i = 0; i < count; ++i)
                if (linear(i).free) {
                    const auto& rigid = w.bodies[i].body;
                    const auto& trial = w.trial[i];
                    linear(i).residual =
                        (rigid.mass_properties.mass() / dt) * (trial.linear_velocity - rigid.linear_velocity) -
                        linear(i).applied;
                    const Mat3 inertia = dynamics::world_inertia(rigid);
                    angular(i).residual = (inertia * (trial.angular_velocity - rigid.angular_velocity)) / dt +
                                          cross(rigid.angular_velocity, inertia * rigid.angular_velocity) -
                                          rigid.accumulated_torque;
                }
        }
        const auto& material = mesh.moduli;
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto& elem = mesh.elements[e];
            const auto& tet = mesh.tets[e];
            auto& work = w.elements[e];
            const auto a = published ? elem.pose_strain(tet, mesh.rest, w.positions)
                                     : std::optional{plus(work.entry, gradient(e, field))};
            if (!a) return false;
            const auto s = strain(*a);
            if (!s) return false;
            work.strain = *s;
            const Mat3 p = times(elem.volume, stress(*s, material.mu, material.mu_bar, material.lambda_bar));
            if (!finite(p)) return false;
            for (std::size_t j = 0; j < 4; ++j) {
                auto& n = nodes[tet[j]];
                if (n.free) n.residual = n.residual + p * elem.shape_gradient[j];
            }
        }
        for (auto& s : scales) s.incident = 0;
        for (const auto& r : rows) {
            if (r.penalty == 0) continue; // Stationary row.
            double force = r.lambda;
            if (mode == Residual::Augmented) {
                const double d = gap(r);
                if (!std::isfinite(d)) return false;
                force = reaction(r.penalty, r.lambda, d);
            }

            if (!std::isfinite(force)) return false;
            Vec3 normal = force * r.normal, tangential{};
            scatter_normal(r, -normal, &Node::residual);
            double friction = r.mu * r.lambda;
            if (friction != 0) {
                auto t = slip(r, field);
                double rho = slip_radius(t, smoothing);
                if (!positive(smoothing) || !positive(rho)) return false;
                tangential = friction * (t / rho);
                scatter_tangent(r, tangential, &Node::residual);
            }
            auto f = normal - tangential;
            if (!finite(f)) return false;
            // A reaction borne entirely by stationary pins cannot relax the
            // certificate for unrelated free nodes.
            for (Id j = 0; j < r.arity; ++j)
                if (nodes[r.ids[j]].free) {
                    scales[0].incident = std::max(scales[0].incident, magnitude(f));
                    break;
                }
            for (Id b : {r.minus, r.plus})
                if (b != none && linear(b).free) {
                    auto arm = b == r.minus ? r.arm : r.plus_arm;
                    auto& s = scales[b + 1];
                    s.incident =
                        std::max({s.incident, magnitude(f), magnitude(cross(arm, f)) / characteristic_length(b)});
                }
        }
        result.force_residual = 0;
        for (Id i = 0; i < scales.size(); ++i) {
            auto& s = scales[i];
            s.error = norm(i, &Node::residual);
            s.tolerance =
                opt.absolute_force_tolerance + opt.relative_force_tolerance * std::max(s.baseline, s.incident);
            if (!std::isfinite(s.tolerance)) return false;
            result.force_residual = std::max(result.force_residual, s.error);
        }
        return std::isfinite(result.force_residual);
    }
    bool project_operator(Frame& g) {
        for (auto& n : nodes) n.factor = n.inertia;
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            auto& work = w.elements[e];
            const auto& m = mesh.moduli;
            bool clamped;
            if (!project(physical_hessian(work.strain, m.mu, m.mu_bar, m.lambda_bar), work.projected, clamped) ||
                (clamped && !increment(result.clamped_hessian_evaluations)))
                return false;
            const auto& elem = mesh.elements[e];
            for (std::size_t a = 0; a < 4; ++a) {
                auto& n = nodes[mesh.tets[e][a]];
                if (n.free)
                    n.factor = plus(n.factor, diagonal_block(work.projected, elem.shape_gradient[a], elem.volume));
            }
        }
        for (auto& r : g.rows()) {
            r.hessian = Mat3::zero();
            const double k = reaction(r.penalty, r.lambda, gap(r)) > 0 ? r.penalty : 0;
            if (k == 0 && r.lambda == 0) continue;
            const double friction = r.mu * r.lambda;
            if (friction != 0) {
                const Vec3 t = slip(r, &Node::displacement);
                const double rho = slip_radius(t, smoothing);
                if (!positive(rho)) return false;
                auto block = Mat3::identity();
                add_dyad(block, -1, r.normal);
                add_dyad(block, -1, t / rho);
                r.hessian = times(friction / rho, block);
            }
            auto translational = r.hessian;
            add_dyad(translational, k, r.normal);
            for (std::size_t a = 0; a < r.arity; ++a) {
                auto& n = nodes[r.ids[a]];
                if (n.free) n.factor = plus(n.factor, times(r.weights[a] * r.weights[a], translational));
            }

            for (Id i : {r.minus, r.plus})
                if (i != none && linear(i).free) {
                    const auto a = i == r.minus ? r.arm : r.plus_arm;
                    const Mat3 cross_arm = columns({0, a.z, -a.y}, {-a.z, 0, a.x}, {a.y, -a.x, 0});
                    linear(i).factor = plus(linear(i).factor, translational);
                    angular(i).factor = plus(
                        angular(i).factor,
                        transpose(cross_arm) *
                            ((i == r.minus ? r.rot_minus : r.rot_plus) ? translational : r.hessian) * cross_arm);
                }
        }
        for (auto& n : nodes) {
            if (!n.free) continue;
            const auto factor = cholesky(n.factor);
            if (!factor) return false;
            n.factor = *factor;
        }
        return true;
    }

    void apply_operator(const Frame& geometry, Vec3 Node::* field) {
        for (auto& n : nodes) n.product = n.inertia * (n.*field);
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto& elem = mesh.elements[e];
            const Mat3 p = apply_projected_hessian(w.elements[e].projected, gradient(e, field), elem.volume);
            for (std::size_t j = 0; j < 4; ++j) {
                auto& n = nodes[mesh.tets[e][j]];
                if (n.free) n.product = n.product + p * elem.shape_gradient[j];
            }
        }
        for (const auto& r : geometry.rows()) {
            if (reaction(r.penalty, r.lambda, gap(r)) > 0)
                scatter_normal(r, (r.penalty * dot(relative_normal(r, field), r.normal)) * r.normal,
                               &Node::product);
            if (r.mu * r.lambda != 0) scatter_tangent(r, r.hessian * slip(r, field), &Node::product);
        }
    }

    bool cg_done() const {
        for (Id i = 0; i < scales.size(); ++i)
            if (norm(i, &Node::cg_r) > scales[i].cg_target) return false;
        return true;
    }
    Status cg(const Frame& g) {
        for (auto& n : nodes) {
            n.direction = {};
            n.cg_r = -n.residual;
        }
        double previous = 0;
        for (int i = 0; i < opt.max_cg_iterations; ++i) {
            for (auto& n : nodes) n.cg_z = n.free ? substitute(n.factor, n.cg_r) : Vec3{};
            const double rz = dot_fields(&Node::cg_r, &Node::cg_z);
            if (!positive(rz)) return Status::NumericalFailure;
            for (auto& n : nodes) n.cg_p = previous == 0 ? n.cg_z : n.cg_z + (rz / previous) * n.cg_p;
            apply_operator(g, &Node::cg_p);
            const double curvature = dot_fields(&Node::cg_p, &Node::product);
            if (!positive(curvature) || !increment(result.cg_iterations)) return Status::NumericalFailure;
            const double alpha = rz / curvature;
            if (!positive(alpha)) return Status::NumericalFailure;
            for (auto& n : nodes) {
                n.direction = n.direction + alpha * n.cg_p;
                n.cg_r = n.cg_r - alpha * n.product;
            }

            previous = rz;
            if (cg_done()) {
                apply_operator(g, &Node::direction);
                for (auto& n : nodes) n.cg_r = -n.residual - n.product;
                if (cg_done()) return Status::Stepped;
                previous = 0;
            }
        }
        return Status::NoConvergence;
    }
    Status line_search(const Frame& g, double slope) {
        constexpr double armijo = 1e-4;
        double scale = 1;
        for (int i = 0; i < opt.max_line_search_trials; ++i, scale *= .5) {
            double change = 0;
            for (auto& n : nodes) {
                n.change = (n.displacement + scale * n.direction) - n.displacement;
                change += dot(n.inertia * ((n.displacement - n.predictor) + .5 * n.change), n.change);
            }
            const auto& m = mesh.moduli;
            for (std::size_t e = 0; e < mesh.tets.size(); ++e)
                change += mesh.elements[e].volume * elastic_change(w.elements[e].strain, gradient(e, &Node::change),
                                                                   m.mu, m.mu_bar, m.lambda_bar);
            for (const auto& r : g.rows()) {
                if (r.penalty == 0) continue;
                const double delta = dot(relative_normal(r, &Node::change), r.normal), g0 = gap(r);
                const double g1 = g0 + delta;
                if (!std::isfinite(g1)) {
                    change = std::numeric_limits<double>::infinity();
                    break;
                }
                const double f0 = reaction(r.penalty, r.lambda, g0), f1 = reaction(r.penalty, r.lambda, g1);
                if (f0 > 0 && f1 > 0)
                    change -= (.5 * f0 + .5 * f1) * delta;
                else if (f0 != f1)
                    change += (.5 * f0 + .5 * f1) * ((f1 - f0) / r.penalty);
                if (r.mu * r.lambda != 0) {
                    const Vec3 t = slip(r, &Node::displacement), d = slip(r, &Node::change);
                    const auto radius_change = slip_radius_change(t, d, smoothing);
                    if (!radius_change) {
                        change = std::numeric_limits<double>::infinity();
                        break;
                    }
                    change += (r.mu * r.lambda) * *radius_change;
                }
            }
            if (std::isfinite(change) && change < 0 && change <= armijo * scale * slope) {
                for (auto& n : nodes) n.displacement = n.displacement + n.change;
                return Status::Stepped;
            }
            if (!increment(result.line_search_backtracks)) return Status::NumericalFailure;
        }
        return Status::NoConvergence;
    }

    Status newton(Frame& g) {
        if (!residual(g.rows(), Residual::Augmented)) return Status::NumericalFailure;

        // Test every subsystem against its own forcing target, including
        // after recomputing the true CG residual.
        for (auto& s : scales) s.initial = std::max(s.baseline, s.error);
        for (int i = 0; !balanced(.2); ++i) {
            if (i == opt.max_outer_iterations) return Status::NoConvergence;
            if (!increment(result.outer_iterations) || !project_operator(g)) return Status::NumericalFailure;
            for (auto& s : scales) {
                double eta = s.initial > 0 ? std::min(.1, std::sqrt(s.error / s.initial)) : .1;
                s.cg_target = std::max(.02 * s.tolerance, eta * s.error);
            }
            const auto cg_status = cg(g);
            if (cg_status != Status::Stepped) return cg_status;
            const double slope = dot_fields(&Node::residual, &Node::direction);
            if (!(slope < 0) || !std::isfinite(slope)) return Status::NumericalFailure;
            const auto search = line_search(g, slope);
            if (search != Status::Stepped) return search;
            if (!residual(g.rows(), Residual::Augmented)) return Status::NumericalFailure;
        }
        return Status::Stepped;
    }

    Status inner(Frame& g) {
        // Reserve part of the mechanical tolerance for the unlagged friction
        // and rounded geometry/velocity certificates.
        for (int pass = 0; pass < opt.max_contact_passes; ++pass) {
            if (!increment(result.contact_passes)) return Status::NumericalFailure;
            const auto status = newton(g);
            if (status != Status::Stepped) return status;
            double gap_error = 0;
            for (auto& r : g.rows()) {
                if (r.penalty == 0) continue;
                const double value = gap(r);
                if (!std::isfinite(value)) return Status::NumericalFailure;
                r.lambda = reaction(r.penalty, r.lambda, value);
                if (!std::isfinite(r.lambda)) return Status::NumericalFailure;
                gap_error = std::max(gap_error, r.lambda > 0 ? std::abs(value) : -value);
            }
            // Test the true regularized friction force after the AL update.
            if (gap_error <= opt.gap_tolerance) {
                if (!residual(g.rows(), Residual::Physical)) return Status::NumericalFailure;
                if (balanced(.5)) return Status::Stepped;
            }
        }
        return Status::NoConvergence;
    }

    bool make_candidate() {
        for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
            auto& n = nodes[i];
            w.positions[i] = n.free ? soft.positions()[i] + n.displacement : soft.positions()[i];
            n.rounded = w.positions[i] - soft.positions()[i];
            w.velocities[i] = n.rounded / dt;
            if (!finite(w.positions[i]) || !finite(w.velocities[i])) return false;
        }

        for (Id i = 0; i < count; ++i) {
            auto& trial = w.trial[i];
            const auto& rigid = w.bodies[i].body;
            trial = rigid;
            if (!linear(i).free) continue;
            trial.position = rigid.position + linear(i).displacement;
            linear(i).rounded = trial.position - rigid.position;
            angular(i).rounded = angular(i).displacement;
            trial.linear_velocity = linear(i).rounded / dt;
            trial.angular_velocity = angular(i).rounded / dt;
            const auto orientation = rotate_by(rigid.orientation, angular(i).rounded);
            if (!orientation || !finite(trial.position) || !finite(trial.linear_velocity) ||
                !finite(trial.angular_velocity))
                return false;
            trial.orientation = *orientation;

            dynamics::clear_forces(trial);
        }
        return true;
    }

    Status certify_published() {
        for (auto& plane : soft.planes())
            for (Id k = 0; k < w.positions.size(); ++k) {
                double gap = dot(w.positions[k] - plane.point, plane.normal);
                if (!std::isfinite(gap)) return Status::NumericalFailure;
                if (gap < -opt.gap_tolerance) return mesh.pinned[k] ? Status::InvalidInput : Status::NoConvergence;
            }
        for (Id i = 0; i < count; ++i) {
            const auto& a = w.trial[i];
            if (auto ha = box(i)) {
                Vec3 h = ha->half_extents();
                // Reuses w.solids matching the w.positions snapshot under certification (entry or trial assembly).
                auto status = certify_box_published({mesh, w.solids, w.positions, a, h}, opt.gap_tolerance);
                if (status != Status::Stepped) return status;
                if (linear(i).free)
                    for (auto& p : w.planes)
                        for (Id k = 0; k < 8; ++k) {
                            auto gap = dot(transform_point(transform(a), corner(h, k)) - p.point, p.normal);
                            if (!(gap >= -opt.gap_tolerance)) return Status::NoConvergence;
                        }
            }
            // No band, witness selection, clipping or multiplier dependence.
            for (Id j = i + 1; j < count; ++j) {
                if (!linear(i).free && !linear(j).free) continue;
                const auto& b = w.trial[j];
                double scale = std::max(characteristic_length(i), characteristic_length(j));
                double gap;
                if (box(i) && box(j)) {
                    Sat query;
                    auto status = sat(box(i)->half_extents(), box(j)->half_extents(),
                                      relative_transform(transform(a), transform(b)), !linear(j).free, query);
                    if (status != Status::Stepped) return status;
                    gap = query.largest;
                } else if (box(i) || box(j)) {
                    Id k = box(i) ? i : j, l = k == i ? j : i;
                    auto& r = w.trial[k];
                    Vec3 ex = absolute(rotate(conjugate(r.orientation), w.trial[l].position - r.position)) -
                              box(k)->half_extents();
                    gap = length({std::max(0., ex.x), std::max(0., ex.y), std::max(0., ex.z)}) +
                          std::min(0., maximum(ex)) - characteristic_length(l);
                } else {
                    double d = length(b.position - a.position);
                    if (d <= roundoff * (characteristic_length(i) + characteristic_length(j)))
                        return Status::IndeterminateGeometry;
                    gap = d - (characteristic_length(i) + characteristic_length(j));
                }
                if (!std::isfinite(gap)) return Status::NumericalFailure;
                if (gap < -opt.gap_tolerance - roundoff * scale) return Status::NoConvergence;
            }
        }
        return Status::Stepped;
    }
    void publish() {
        for (std::size_t i = 0; i < mesh.rest.size(); ++i) {
            if (mesh.pinned[i]) continue;
            soft.positions()[i] = w.positions[i];
            soft.velocities()[i] = w.velocities[i];
        }
        std::fill(soft.forces().begin(), soft.forces().end(), Vec3{});

        for (Id i = 0; i < count; ++i)
            if (linear(i).free) w.bodies[i].body = w.trial[i];
    }
    Status unresolved_precision(const Frame& g) const {
        // A full ULP beyond the gap allowance matters only when the actual
        // rounded state failed certification. Never enlarge the allowance.
        const auto spacing = [](Vec3 x) {
            const double a = magnitude(x);
            return std::nextafter(a, std::numeric_limits<double>::infinity()) - a;
        };
        for (const auto& r : g.rows()) {
            if (r.gap >= -opt.gap_tolerance && (r.lambda == 0 || std::abs(r.gap) <= opt.gap_tolerance)) continue;

            double ulp = 0;
            for (Id i : {r.minus, r.plus})
                if (i != none && linear(i).free) ulp = std::max(ulp, spacing(w.trial[i].position));
            for (std::size_t j = 0; j < r.arity; ++j)
                if (nodes[r.ids[j]].free) ulp = std::max(ulp, spacing(w.positions[r.ids[j]]));
            if (ulp > opt.gap_tolerance && opt.gap_tolerance > 0) return Status::NumericalFailure;
        }
        // Compare failing force components with the local inertia block times one ULP.
        const double tolerance = scales[0].tolerance;
        for (Id i = 0; i < mesh.rest.size(); ++i)
            if (nodes[i].free && magnitude(nodes[i].residual) > tolerance &&
                nodes[i].inertia(0, 0) * spacing(w.positions[i]) > tolerance)
                return Status::NumericalFailure;
        for (Id i = 0; i < count; ++i)
            if (linear(i).free) {
                const auto tau = scales[i + 1].tolerance;
                if (magnitude(linear(i).residual) > tau &&
                    linear(i).inertia(0, 0) * spacing(w.trial[i].position) > tau)
                    return Status::NumericalFailure;
                if (magnitude(angular(i).residual) / characteristic_length(i) > tau &&
                    frobenius_norm(angular(i).inertia) * spacing(angular(i).rounded) / characteristic_length(i) >
                        tau)
                    return Status::NumericalFailure;
            }
        return Status::NoConvergence;
    }

    // A free soft trial supplies an endpoint and a warm start. Restore the
    // entry arrays before evaluating any coupled or publication residual.
    Status free_trial() {
        std::copy(soft.positions().begin(), soft.positions().end(), w.positions.begin());
        std::copy(soft.velocities().begin(), soft.velocities().end(), w.velocities.begin());
        std::copy(soft.forces().begin(), soft.forces().end(), w.saved_forces.begin());
        const softbody::SoftBodyStepOptions options{.absolute_force_tolerance = opt.absolute_force_tolerance,
                                                    .relative_force_tolerance = opt.relative_force_tolerance,
                                                    .max_outer_iterations = opt.max_outer_iterations,
                                                    .max_cg_iterations = opt.max_cg_iterations,
                                                    .max_line_search_trials = opt.max_line_search_trials};
        const auto unbound = soft.step(dt, options);
        result.outer_iterations = unbound.outer_iterations;
        result.cg_iterations = unbound.cg_iterations;
        result.line_search_backtracks = unbound.line_search_backtracks;
        result.clamped_hessian_evaluations = unbound.clamped_hessian_evaluations;
        result.force_residual = unbound.force_residual;

        if (unbound.status != softbody::SoftBodyStepStatus::Stepped) return map_soft_status(unbound.status);
        for (Id i = 0; i < mesh.rest.size(); ++i) {
            nodes[i].displacement = soft.positions()[i] - w.positions[i];
            soft.positions()[i] = w.positions[i];
            soft.velocities()[i] = w.velocities[i];
            soft.forces()[i] = w.saved_forces[i];
        }
        return Status::Stepped;
    }
    Status run() {
        if (!initialize()) return Status::NumericalFailure;
        Frame* frame = &w.entry;
        Frame* fresh = &w.fresh;
        auto status = assemble(*frame, false);
        if (status != Status::Stepped) return status;
        if (std::ranges::none_of(nodes, &Node::free)) {
            for (auto& r : frame->rows()) result.max_penetration = std::max(result.max_penetration, -r.gap);
            if (!make_candidate()) return Status::NumericalFailure;
            status = certify_published();
            if (status != Status::Stepped) return status;
            std::ranges::fill(soft.forces(), Vec3{});
            return Status::Stepped;
        }
        for (std::size_t e = 0; e < mesh.tets.size(); ++e) {
            const auto a = mesh.elements[e].pose_strain(mesh.tets[e], mesh.rest, soft.positions());
            if (!a) return Status::NumericalFailure;
            w.elements[e].entry = *a;
        }
        for (auto& n : nodes) n.displacement = n.predictor;
        if (!residual({}, Residual::Physical)) return Status::NumericalFailure;

        for (auto& s : scales) s.baseline = std::max(s.baseline, s.error);
        if (!soft.plane_count() && !frame->contact) {
            status = free_trial();
            if (status != Status::Stepped) return status;
            // The rigid predictors already contain exactly one free velocity update.
            if (!make_candidate()) return Status::NumericalFailure;
            status = assemble(*fresh, true);
            if (status == Status::Stepped) {
                if (!fresh->contact) {
                    if (!residual(fresh->rows(), Residual::Published)) return Status::NumericalFailure;
                    if (balanced(1)) {
                        status = certify_published();
                        if (status != Status::Stepped) return status;
                        publish();
                        return Status::Stepped;
                    }
                }
                if (!frame->count) std::swap(frame, fresh);
            } else if (status != Status::IndeterminateGeometry || frame->count == 0)
                return status;
            else
                for (auto& n : nodes) n.displacement = {};
        }
        for (int pass = 0; pass < opt.max_geometry_passes; ++pass) {
            ++result.geometry_passes;
            status = inner(*frame);
            if (status != Status::Stepped) return status;
            if (!make_candidate()) return Status::NumericalFailure;
            status = assemble(*fresh, true);
            if (status != Status::Stepped) return status;
            bool settled = transfer(*frame, *fresh);
            result.active_contacts = 0;
            result.max_penetration = 0;
            double active_gap = 0;
            for (auto& r : fresh->rows()) {
                result.max_penetration = std::max(result.max_penetration, -r.gap);
                if (r.lambda > 0) {
                    ++result.active_contacts;
                    active_gap = std::max(active_gap, std::abs(r.gap));
                }
            }
            if (!residual(fresh->rows(), Residual::Published)) return Status::NumericalFailure;
            // Publish only after active contact keys settle and rounded balance and geometry certificates pass.
            if (settled && std::max(active_gap, result.max_penetration) <= opt.gap_tolerance && balanced(1)) {
                status = certify_published();
                if (status != Status::Stepped) return status;
                publish();
                return Status::Stepped;
            }
            if (settled && pass + 1 == opt.max_geometry_passes) return unresolved_precision(*fresh);
            std::swap(frame, fresh);
        }
        return Status::NoConvergence;
    }
};
RigidSoftStepResult RigidSoftNetwork::step(SoftBody& soft, double dt, const RigidSoftStepOptions& o) {
    if (!workspace_ || !positive(dt) || !finite(workspace_->gravity) || !finite(soft.gravity()) ||
        !workspace_->mesh.matches(soft) || !nonnegative(o.absolute_force_tolerance) ||
        !nonnegative(o.relative_force_tolerance) || !nonnegative(o.gap_tolerance) ||
        !positive(o.friction_smoothing_velocity) || o.max_outer_iterations < 0 || o.max_cg_iterations < 0 ||
        o.max_line_search_trials < 0 || o.max_contact_passes < 0 || o.max_geometry_passes < 0)
        return {Status::InvalidInput};
    const auto& mesh = workspace_->mesh;
    for (Id i = 0; i < mesh.rest.size(); ++i)
        if (!finite(soft.positions()[i]) || !finite(soft.velocities()[i]) || !finite(soft.forces()[i]) ||
            (mesh.pinned[i] && (!same(soft.positions()[i], mesh.rest[i]) || !same(soft.velocities()[i], {}))))
            return {Status::InvalidInput};
    bool unsupported = soft.plane_count() > soft_plane_capacity();
    for (const auto& c : rigid_bodies()) {
        const auto& r = c.body;
        if (c.shape.valueless_by_exception() || !finite(r.position) || !finite(r.linear_velocity) ||
            !finite(r.angular_velocity) || !finite(r.accumulated_force) || !finite(r.accumulated_torque) ||
            !(std::abs(norm_squared(r.orientation) - 1) <= roundoff) || !nonnegative(c.soft_friction) ||
            !nonnegative(c.rigid_friction))
            return {Status::InvalidInput};
        unsupported |= std::holds_alternative<geometry::Capsule>(c.shape) ||
                       (!mesh.box_manifold_boundary && std::holds_alternative<geometry::Box>(c.shape));
    }
    if (unsupported) return {Status::UnsupportedConfiguration};
    if (!positive(dt * dt)) return {Status::NumericalFailure};
    Workspace::Solver solver{*workspace_, soft, o, dt};
    solver.result.status = solver.run();
    return solver.result;
}
} // namespace physics::coupling
