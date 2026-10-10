#pragma once

#include "mesh_geometry.h"
#include "physics/coupling/rigid_soft_coupler.h"
#include "physics/coupling/rigid_soft_network.h"
#include "physics/geometry/shapes.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"
#include "physics/world/physics_world.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace viewer {

enum class Scene { Geometry, Slide, Elastic, Pair, Network, Seesaw, Overhang, Tower, Wave };
using Face = std::array<std::size_t, 3>;

// F1 retains its own interpolated simulation. F2-F9 display completed ticks directly.
struct Playback {
    Scene scene = Scene::Geometry;
    physics::world::PhysicsWorld world{};
    std::optional<physics::softbody::SoftBody> soft;
    std::optional<physics::coupling::RigidSoftCoupler> pair;
    std::optional<physics::coupling::CoupledRigidBody> ball;
    std::optional<physics::coupling::RigidSoftNetwork> network;
    std::vector<Face> faces;
    std::vector<Vertex> surface;

    std::uint64_t steps = 0;
    std::size_t contacts = 0;
    double credit = 0.0;
    bool paused = false;
    const char* failure = nullptr;

    double drop_x = -0.55; // Initial sphere offset for the seesaw, retained on replay.

    double dt() const;
    void reset(Scene selection, double offset = -0.55);
    void toggle_pause();
    void single_step();
    void advance(double elapsed, int ticks_per_second = 60);
    std::string title() const;

private:
    const char* initialize();
    void tick();
    void update_surface();
};

// F2-F9 use only boxes and spheres.
physics::math::Vec3 mesh_scale(const physics::geometry::ConvexShape& shape);

} // namespace viewer
