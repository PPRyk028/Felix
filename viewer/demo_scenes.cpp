#include "demo_scenes.h"

#include "simulation.h"
#include "physics/dynamics/mass_properties.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <map>
#include <sstream>
#include <utility>
#include <variant>

namespace viewer {
namespace {

using namespace physics;
using dynamics::MassProperties;
using geometry::Box;
using geometry::Sphere;
using math::Vec3;
using softbody::TetrahedronIndices;

constexpr Vec3 gravity{0, -9.81, 0};
constexpr std::size_t top_center = 10;

std::optional<softbody::SoftBody> cushion() {
    // Two by one by two cells. Alternate the five-tet split so shared diagonals agree.
    std::array<Vec3, 18> rest;
    std::array<bool, 18> pinned;
    std::array<TetrahedronIndices, 20> elements;
    std::size_t node = 0, element = 0;
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 0; ++y) {
            for (int x = -1; x <= 1; ++x) {
                rest[node] = {0.6 * x, 0.54 * y, 0.5 * z};
                pinned[node++] = y == -1;
            }
        }
    }
    constexpr std::array<int, 8> corner{0, 1, 3, 4, 6, 7, 9, 10};
    constexpr TetrahedronIndices split[]{{0, 3, 5, 6}, {1, 0, 3, 5}, {2, 0, 3, 6}, {4, 0, 5, 6}, {7, 3, 5, 6}};
    for (int z = 0; z < 2; ++z) {
        for (int x = 0; x < 2; ++x) {
            const bool reflect = (x + z) % 2 == 0;
            for (auto tet : split) {
                for (auto& i : tet) {
                    i = 6 * z + x + corner[i ^ reflect];
                }
                const auto [a, b, c, d] = tet;
                if (dot(rest[b] - rest[a], cross(rest[c] - rest[a], rest[d] - rest[a])) < 0.0) {
                    std::swap(tet[0], tet[1]);
                }
                elements[element++] = tet;
            }
        }
    }
    return softbody::create_soft_body(rest, elements, {350, 0.3, 8}, pinned).body;
}

std::optional<softbody::SoftBody> supports() {
    // Two disconnected pyramids. The only load path between them is the beam.
    std::array<Vec3, 10> x{};
    std::array<bool, 10> pins{};
    for (int base : {0, 5}) {
        const double center = base == 0 ? -0.8 : 0.8;
        for (int i = 0; i < 4; ++i) {
            x[base + i] = {center + (i & 1 ? 0.36 : -0.36), -0.60, i & 2 ? 0.38 : -0.38};
            pins[base + i] = true;
        }
        x[base + 4] = {center, 0, 0};
    }
    constexpr std::array<TetrahedronIndices, 4> tets{{
        {0, 2, 3, 4}, {0, 3, 1, 4}, {5, 7, 8, 9}, {5, 8, 6, 9}
    }};
    return softbody::create_soft_body(x, tets, {200, 0.3, 8}, pins).body;
}

// One cell through the thickness and depth. All cells share the same face diagonals.
template <std::size_t cells>
std::optional<softbody::SoftBody> strip(Vec3 origin, Vec3 size, softbody::SoftBodyMaterial material,
                                        bool clamp_left) {
    constexpr std::size_t row = cells + 1;
    std::array<Vec3, 4 * row> positions;
    std::array<bool, 4 * row> pins;
    std::array<TetrahedronIndices, 6 * cells> tets;
    for (std::size_t i = 0; i < row; ++i) {
        for (int j = 0; j < 4; ++j) {
            const auto node = i + row * j;
            positions[node] = origin + Vec3{size.x * i / cells, j & 1 ? size.y : 0, j & 2 ? size.z : 0};
            pins[node] = clamp_left ? i == 0 : !(j & 1);
        }
    }
    constexpr TetrahedronIndices split[]{{0, 1, 3, 7}, {1, 0, 5, 7}, {2, 0, 3, 7},
                                         {0, 2, 6, 7}, {0, 4, 5, 7}, {4, 0, 6, 7}};
    std::size_t index = 0;
    for (std::size_t i = 0; i < cells; ++i) {
        for (auto tet : split) {
            for (auto& v : tet) v = i + (v & 1) + row * (v / 2);
            tets[index++] = tet;
        }
    }
    return softbody::create_soft_body(positions, tets, material, pins).body;
}

coupling::CoupledRigidBody sphere_at(Vec3 center, double mass, double radius) {
    return {{.position = center, .mass_properties = MassProperties::sphere(mass, radius).value()}, Sphere(radius)};
}

coupling::CoupledRigidBody box_at(Vec3 center, double mass, Vec3 half) {
    return {{.position = center, .mass_properties = MassProperties::box(mass, 2 * half).value()}, Box(half)};
}

std::vector<Face> exterior(const softbody::SoftBody& soft) {
    // Outward winding for positive tetrahedra. Interior faces occur twice.
    std::map<Face, Face> boundary;
    for (const auto& [a, b, c, d] : soft.tetrahedra()) {
        for (Face face : {Face{b, c, d}, Face{a, d, c}, Face{a, b, d}, Face{a, c, b}}) {
            Face key = face;
            std::sort(key.begin(), key.end());
            if (!boundary.erase(key)) {
                boundary.emplace(key, face);
            }
        }
    }
    std::vector<Face> faces;
    faces.reserve(boundary.size());
    for (const auto& entry : boundary) {
        faces.push_back(entry.second);
    }
    return faces;
}

} // namespace

Vec3 mesh_scale(const geometry::ConvexShape& shape) {
    if (const auto* box = std::get_if<Box>(&shape)) {
        return 2.0 * box->half_extents();
    }
    const double scale = std::get<Sphere>(shape).radius() / sphere_radius;
    return {scale, scale, scale};
}

void Playback::update_surface() {
    const auto p = soft->positions();
    std::size_t i = 0;
    for (const auto& [a, b, c] : faces) {
        const auto n = normalized(cross(p[b] - p[a], p[c] - p[a]));
        if (!n) {
            surface.clear();
            failure = "Degenerate surface";
            return;
        }
        for (auto v : {p[a], p[b], p[c]}) {
            surface[i++] = {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
                            static_cast<float>(n->x), static_cast<float>(n->y), static_cast<float>(n->z)};
        }
    }
}

double Playback::dt() const {
    switch (scene) {
    case Scene::Slide: return 1.0 / 120.0;
    case Scene::Overhang: return 0.008;
    case Scene::Tower: return 0.004;
    default: return 1.0 / 240.0;
    }
}

const char* Playback::initialize() {
    if (scene == Scene::Geometry) {
        return nullptr;
    }
    if (scene == Scene::Slide) {
        world.set_gravity(gravity);
        world.add_body({{.position = {0, -0.75, 0}}, Box({2.45, 0.15, 1}), 0.19});
        const Vec3 half{0.5, 0.28, 0.4};
        world.add_body({{.position = {-1.46, 0.88, 0}, .linear_velocity = {2.5, 0, 0},
                         .mass_properties = MassProperties::box(1, 2 * half).value()}, Box(half), 0.19});
        return nullptr;
    }

    if (scene == Scene::Tower) {
        world.set_gravity(gravity);
        constexpr double floor_y = -1.15;
        world.add_body({{.position = {0, floor_y - 0.1, 0}}, Box({4.2, 0.1, 1.55}), 0.38});
        constexpr Vec3 half{0.37, 0.37, 0.4};
        for (int layer = 0; layer < 3; ++layer) {
            const auto block = box_at({-0.55, floor_y + half.y + 0.0013 + layer * 0.7413, 0}, 1, half);
            world.add_body({block.body, block.shape, 0.32});
        }
        // Aim just above the bottom seam so the sphere hits the tower before the floor.
        auto sphere = sphere_at({-2.85, -0.36, 0}, 4, 0.34);
        sphere.body.linear_velocity = {9, 1, 0};
        world.add_body({sphere.body, sphere.shape, 0.12});
        return nullptr;
    }

    switch (scene) {
    case Scene::Seesaw: soft = supports(); break;
    case Scene::Overhang: soft = strip<1>({-0.1, 0, -0.25}, {0.8, 0.15, 0.9}, {1e6, 0.3, 120}, false); break;
    case Scene::Wave: soft = strip<12>({-1.5, -0.16, -0.24}, {3, 0.32, 0.48}, {4000, 0.3, 4}, true); break;
    default: soft = cushion(); break;
    }
    if (!soft) {
        return "SoftBody creation failed";
    }
    faces = exterior(*soft);
    surface.resize(3 * faces.size());
    if (scene == Scene::Wave) {
        // A single transverse velocity pulse at the free end. No scripted motion afterwards.
        for (std::size_t i = 0; i < soft->node_count(); ++i) {
            const double u = std::max(0.0, (soft->rest_positions()[i].x - 0.75) / 0.75);
            soft->velocities()[i].y = 4.5 * u * u;
        }
        return nullptr;
    }
    if (scene == Scene::Elastic) {
        for (std::size_t i = 0; i < soft->node_count(); ++i) {
            if (!soft->is_pinned(i)) {
                soft->positions()[i] = soft->rest_positions()[i] + Vec3{0.38, 0.22, 0};
            }
        }
        return nullptr;
    }

    if (scene != Scene::Overhang) soft->set_gravity(gravity);
    if (scene == Scene::Pair) {
        ball = sphere_at({0, 0.22 + 0.12, 0}, 0.16, 0.22);
        pair = coupling::create_rigid_soft_coupler(*soft).coupler;
        return pair ? nullptr : "RigidSoftCoupler creation failed";
    }

    network = coupling::create_rigid_soft_network(*soft).network;
    if (!network) {
        return "RigidSoftNetwork creation failed";
    }
    network->set_rigid_gravity(gravity);
    const auto add = [&](const coupling::CoupledRigidBody& item) {
        return network->add_rigid_body(item).has_value();
    };
    bool ready;
    if (scene == Scene::Overhang) {
        // A glancing hit sends the ball across the pad and off its +X edge.
        auto block = box_at({-0.22, 0.3, 0}, 0.25, {0.06, 0.06, 0.055});
        block.body.linear_velocity.x = 0.65;
        block.soft_friction = 0.4;
        block.rigid_friction = 0.02;
        auto sphere = sphere_at({-0.04, 0.28, 0.06}, 0.025, 0.04);
        sphere.soft_friction = 0.04;
        ready = add({{.position = {-0.5, 0.21, 0}}, Box({0.5, 0.03, 0.25})}) && add(block) && add(sphere);
    } else if (scene == Scene::Seesaw) {
        ready = add(box_at({0, 0.08, 0}, 0.48, {1.25, 0.08, 0.5})) &&
                add(sphere_at({drop_x, 0.36 + 0.25, 0}, 0.4, 0.20));
    } else {
        ready = add(box_at({0, 0.12, 0}, 0.18, {0.36, 0.12, 0.32})) &&
                add(sphere_at({0, 0.22 + 0.12 + 0.24, 0}, 0.16, 0.22));
    }
    return ready ? nullptr : "Network registration failed";
}

void Playback::reset(Scene selection, double offset) {
    Playback next;
    next.scene = selection;
    next.drop_x = offset;
    try {
        next.failure = next.initialize();
    } catch (const std::exception&) {
        next.failure = "Scene setup failed";
    }
    if (next.failure) {
        *this = Playback{};
        scene = selection;
        drop_x = offset;
        failure = next.failure;
        return;
    }
    *this = std::move(next);
    if (soft) {
        update_surface();
    }
}

void Playback::tick() {
    if (scene == Scene::Slide || scene == Scene::Tower) {
        using enum world::WorldStepStatus;
        world::WorldStepOptions options;
        if (scene == Scene::Tower) {
            // Stacked contacts need more sweeps than a single resting manifold.
            options.max_velocity_iterations = 4096;
            options.max_position_iterations = 1024;
            options.max_position_passes = 24;
        }
        const auto result = world.step(dt(), options);
        switch (result.status) {
        case Stepped: break;
        case InvalidInput: failure = "InvalidInput"; return;
        case UnsupportedPair: failure = "UnsupportedPair"; return;
        case IndeterminateGeometry: failure = "IndeterminateGeometry"; return;
        case NoConvergence: failure = "NoConvergence"; return;
        case NumericalFailure: failure = "NumericalFailure"; return;
        }
        contacts = result.velocity_manifolds;
    } else if (scene == Scene::Elastic || scene == Scene::Wave) {
        using enum softbody::SoftBodyStepStatus;
        switch (soft->step(dt()).status) {
        case Stepped: break;
        case InvalidInput: failure = "InvalidInput"; return;
        case NoConvergence: failure = "NoConvergence"; return;
        case NumericalFailure: failure = "NumericalFailure"; return;
        }
    } else {
        using enum coupling::RigidSoftStepStatus;
        coupling::RigidSoftStepResult result;
        if (pair) {
            ball->body.accumulated_force = ball->body.mass_properties.mass() * gravity;
            result = pair->step(*soft, ball->body, ball->shape, 0.0, dt());
        } else {
            coupling::RigidSoftStepOptions options;
            if (scene == Scene::Overhang) {
                // The table-rim transition uses the same budgets and friction scale as overhang().
                options.max_contact_passes = 250;
                options.max_geometry_passes = 50;
                options.gap_tolerance = 1e-9;
                options.friction_smoothing_velocity = 0.01;
            }
            result = network->step(*soft, dt(), options);
        }
        switch (result.status) {
        case Stepped: break;
        case InvalidInput: failure = "InvalidInput"; return;
        case UnsupportedConfiguration: failure = "UnsupportedConfiguration"; return;
        case IndeterminateGeometry: failure = "IndeterminateGeometry"; return;
        case NoConvergence: failure = "NoConvergence"; return;
        case NumericalFailure: failure = "NumericalFailure"; return;
        }
        contacts = result.active_contacts;
    }
    ++steps;
    if (soft) {
        update_surface();
    }
}

void Playback::toggle_pause() {
    if (scene != Scene::Geometry && !failure) {
        paused = !paused;
        credit = 0;
    }
}

void Playback::single_step() {
    if (paused && !failure) {
        tick();
    }
}

void Playback::advance(double elapsed, int ticks_per_second) {
    if (scene == Scene::Geometry || paused || failure) {
        return;
    }
    // Discard long-frame debt beyond eight ticks.
    credit += std::min(elapsed * ticks_per_second, 8.0);
    while (credit >= 1 && !failure) {
        tick();
        credit -= 1;
    }
}

std::string Playback::title() const {
    constexpr const char* names[]{"Geometry", "Box slide", "FEM release", "Ball on cushion", "Ball on box on cushion",
                                  "Seesaw [4/5/6]", "Table edge", "Tower impact", "Elastic wave"};
    std::ostringstream text;
    text << "F" << static_cast<int>(scene) + 1 << " " << names[static_cast<int>(scene)] << " | ";
    if (failure) {
        text << failure << " | stopped at step " << steps;
        return text.str();
    }
    text << (paused ? "Paused" : "Running") << " | step " << steps
         << std::fixed << std::setprecision(3);
    if (scene == Scene::Slide) {
        text << " | vx " << world.body(1).body.linear_velocity.x << " | velocity manifolds " << contacts;
    } else if (scene == Scene::Tower) {
        text << " | velocity manifolds " << contacts;
    } else if (scene == Scene::Seesaw) {
        text << " | L/R y " << soft->positions()[4].y << " / " << soft->positions()[9].y;
    } else if (scene == Scene::Wave) {
        text << " | tip dy " << soft->positions().back().y - soft->rest_positions().back().y;
    } else if (soft) {
        if (scene != Scene::Overhang) text << " | top center y " << soft->positions()[top_center].y;
        if (scene != Scene::Elastic) text << " | contacts " << contacts;
    }
    return text.str();
}

} // namespace viewer
