#include "demo_scenes.h"

#include "simulation.h"
#include "physics/math/vec3.h"
#include "physics/softbody/soft_body.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using physics::math::Vec3;
using viewer::Playback;
using viewer::Scene;

void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void check_surface(const Playback& p) {
    const auto x = p.soft->positions();
    check(p.surface.size() == 96, "32 exterior triangles");
    std::size_t i = 0;
    for (const auto& face : p.faces) {
        const auto& v = p.surface[i];
        const Vec3 n{v.nx, v.ny, v.nz};
        const auto [a, b, c] = face;
        check(std::abs(length(n) - 1) < 1e-6 && dot(n, cross(x[b] - x[a], x[c] - x[a])) > 0,
              "unit normal follows winding");
        for (auto node : face) {
            const auto& vertex = p.surface[i++];
            check(vertex.px == float(x[node].x) && vertex.py == float(x[node].y) &&
                  vertex.pz == float(x[node].z), "surface uses current published positions");
        }
    }
}

void check_boundary(const Playback& p) {
    std::set<viewer::Face> seen;
    const auto x = p.soft->rest_positions();
    for (auto face : p.faces) {
        const auto [a, b, c] = face;
        const Vec3 n = cross(x[b] - x[a], x[c] - x[a]);
        std::sort(face.begin(), face.end());
        check(seen.insert(face).second, "unique face");
        int owners = 0;
        for (const auto& tet : p.soft->tetrahedra()) {
            int matches = 0;
            std::size_t opposite = 0;
            for (auto j : tet) {
                if (j == a || j == b || j == c) {
                    ++matches;
                } else {
                    opposite = j;
                }
            }
            if (matches == 3) {
                ++owners;
                check(dot(n, x[opposite] - x[a]) < 0, "outward face");
            }
        }
        check(owners == 1, "no shared interior faces");
    }
}

std::vector<double> play(Playback& p, Scene scene) {
    p.reset(scene);
    check(!p.failure && p.steps == 0 && !p.paused && p.contacts == 0, "fresh scene");
    Playback control;
    if (p.soft) {
        check_boundary(p);
        check_surface(p);
    }
    if (scene == Scene::Slide) {
        const Vec3 scale = viewer::mesh_scale(p.world.body(1).shape);
        check(scale.x == 1 && scale.y == 0.56 && scale.z == 0.8, "box full dimensions");
    } else if (scene == Scene::Pair || scene == Scene::Network) {
        control.reset(scene);
        check(!control.failure, "control setup");
        if (p.network) {
            const auto box = control.network->rigid_body(0);
            control.network->clear_rigid_bodies();
            check(control.network->add_rigid_body(box).has_value(), "box-only control");
        }
        const auto& sphere = p.ball ? *p.ball : p.network->rigid_body(1);
        const auto scale = viewer::mesh_scale(sphere.shape);
        check(scale.x == scale.y && scale.y == scale.z &&
              std::abs(scale.x * viewer::sphere_radius - 0.22) < 1e-15, "uniform ball radius");
    }

    std::vector<double> trace;
    double min_extension = 1, extra_sag = 0, extra_drop = 0;
    std::size_t peak = 0;
    constexpr std::uint64_t sample_steps = 240;
    for (std::uint64_t i = 1; i <= sample_steps; ++i) {
        p.advance(1.0 / 60);
        if (p.failure) {
            std::cerr << p.title() << '\n';
        }
        check(!p.failure && p.steps == i, "one successful tick");
        peak = std::max(peak, p.contacts);
        trace.push_back(static_cast<double>(p.contacts));
        if (scene == Scene::Slide) {
            const auto& box = p.world.body(1).body;
            trace.insert(trace.end(), {box.position.x, box.position.y, box.linear_velocity.x});
            if (i == 30) {
                check(box.position.y < 0.65 && box.linear_velocity.x == 2.5, "free fall before impact");
            }
            continue;
        }

        check_surface(p);
        const auto x = p.soft->positions();
        for (auto v : x) {
            trace.insert(trace.end(), {v.x, v.y, v.z});
        }
        check(length(x[7] - p.soft->rest_positions()[7]) == 0, "bottom center fixed");
        const double center_length = length(x[10] - x[7]);
        if (scene == Scene::Elastic && i == 1) {
            check(center_length > 0.8, "center edge remains stretched after first step");
        }
        min_extension = std::min(min_extension, center_length - 0.54);
        if (p.ball) {
            check(control.soft->step(p.dt()).status == physics::softbody::SoftBodyStepStatus::Stepped,
                  "gravity-only control");
            extra_sag = std::max(extra_sag, control.soft->positions()[10].y - x[10].y);
        } else if (p.network) {
            control.advance(1.0 / 60);
            check(!control.failure, "box-only step");
            extra_drop = std::max(extra_drop, control.network->rigid_body(0).body.position.y -
                                             p.network->rigid_body(0).body.position.y);
            extra_sag = std::max(extra_sag, control.soft->positions()[10].y - x[10].y);
        }
        if (p.ball || p.network) {
            const auto& ball = p.ball ? p.ball->body : p.network->rigid_body(1).body;
            trace.insert(trace.end(), {ball.position.y, ball.linear_velocity.y});
            if (i == 30) {
                check(std::abs(ball.linear_velocity.y + i * p.dt() * 9.81) < 1e-10, "one gravity load");
            }
            if (i == 60) {
                check(ball.linear_velocity.y > 0, "impact reverses downward motion");
            }
        }
    }
    if (scene == Scene::Slide) {
        const auto& box = p.world.body(1).body;
        check(peak > 0 && std::abs(box.linear_velocity.x) < 1e-6 &&
              std::abs(box.position.y + 0.32) < 0.001, "box slides to rest on floor");
    } else if (scene == Scene::Elastic) {
        check(min_extension < 0, "center edge recovers past its rest length");
    } else {
        check(peak > 0 && extra_sag > 0.001, "contact depresses cushion beyond control");
        if (p.network) {
            check(extra_drop > 0.001, "sphere loads the box");
        }
    }
    std::cout << p.title() << " peak=" << peak;
    if (p.soft) {
        std::cout << " min extension=" << min_extension << " extra sag=" << extra_sag << " extra drop=" << extra_drop;
    }
    std::cout << '\n';
    p.advance(1.0 / 60);
    check(!p.failure && p.steps == sample_steps + 1, "simulation continues past the sample window");
    return trace;
}

void controls_and_failure() {
    Playback p;
    p.toggle_pause();
    p.single_step();
    check(!p.paused && p.steps == 0, "geometry does not enter physics playback");
    p.reset(Scene::Pair);
    p.advance(1);
    check(p.steps == 8, "slow frame cap");
    p.advance(0.5 / 60);
    p.toggle_pause();
    p.advance(10);
    check(p.steps == 8, "pause");
    p.single_step();
    check(p.steps == 9, "single step");
    check_surface(p);
    p.toggle_pause();
    p.single_step();
    p.advance(0.5 / 60);
    check(p.steps == 9, "no pause debt or running single step");
    const auto y = p.ball->body.position.y;
    const auto x = p.soft->positions()[10];
    check(p.soft->add_plane({}), "create unsupported configuration");
    p.advance(1);
    check(p.failure && p.title().find("UnsupportedConfiguration") != std::string::npos, "visible failure");
    p.soft->clear_planes();
    p.toggle_pause();
    p.single_step();
    p.advance(1);
    check(p.failure && p.steps == 9 && p.ball->body.position.y == y &&
          length(p.soft->positions()[10] - x) == 0, "no retry, retain rigid and soft pose");
    check_surface(p);
    p.reset(Scene::Pair);
    p.advance(1.0 / 60);
    check(!p.failure && p.steps == 1, "recovery on reset");
    p.reset(Scene::Network);
    check(p.network && !p.ball && !p.pair && p.steps == 0 && p.credit == 0, "switch discards pair and clock");
    p.reset(Scene::Geometry);
    p.toggle_pause();
    p.single_step();
    p.advance(1);
    check(!p.paused && !p.soft && !p.network && p.surface.empty() && p.steps == 0, "clear old scene");
}

} // namespace

int main() {
    controls_and_failure();
    Playback p;
    for (auto scene : {Scene::Slide, Scene::Elastic, Scene::Pair, Scene::Network}) {
        const auto first = play(p, scene);
        check(first == play(p, scene), "deterministic reset and replay");
    }
}
