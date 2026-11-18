#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include "collision_debug.h"
#include "mesh_geometry.h"
#include "simulation.h"
#include "physics/geometry/shapes.h"
#include "physics/math/mat3.h"
#include "physics/math/quat.h"
#include "physics/math/transform.h"
#include "physics/math/vec3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace {

using physics::math::Vec3;
using Mat4 = std::array<float, 16>; // Column-major storage, multiplying column vectors.

Mat4 model_matrix(const physics::math::Transform& transform) {
    const physics::math::Mat3 rotation = physics::math::to_mat3(transform.rotation);
    Mat4 matrix{};
    // Buro Mat3 has row-major storage. Copy by mathematical row/column, never
    // reinterpret its memory as the column-major OpenGL upload format.
    for (std::size_t column = 0; column < 3; ++column) {
        for (std::size_t row = 0; row < 3; ++row) {
            matrix[4 * column + row] = static_cast<float>(rotation(row, column));
        }
    }
    matrix[12] = static_cast<float>(transform.translation.x);
    matrix[13] = static_cast<float>(transform.translation.y);
    matrix[14] = static_cast<float>(transform.translation.z);
    matrix[15] = 1.0f;
    return matrix;
}

// Looks at the origin along camera-local -Z. The orbit's positive distance and
// clamped elevation guarantee a nonzero eye and a nondegenerate up basis.
Mat4 view_matrix(Vec3 eye) {
    const Vec3 forward = *physics::math::normalized(-eye);
    const Vec3 right = *physics::math::normalized(physics::math::cross(forward, {0.0, 1.0, 0.0}));
    const Vec3 up = physics::math::cross(right, forward);
    return {static_cast<float>(right.x), static_cast<float>(up.x), static_cast<float>(-forward.x), 0.0f,
            static_cast<float>(right.y), static_cast<float>(up.y), static_cast<float>(-forward.y), 0.0f,
            static_cast<float>(right.z), static_cast<float>(up.z), static_cast<float>(-forward.z), 0.0f,
            static_cast<float>(-physics::math::dot(right, eye)),
            static_cast<float>(-physics::math::dot(up, eye)),
            static_cast<float>(physics::math::dot(forward, eye)), 1.0f};
}

// Positive framebuffer aspect; right-handed OpenGL depth maps -near/-far to
// NDC -1/+1 after division by clip W = -camera Z.
Mat4 projection_matrix(double aspect) {
    constexpr double vertical_fov = 50.0 * std::numbers::pi / 180.0;
    constexpr double near_plane = 0.1, far_plane = 100.0;
    const double focal = 1.0 / std::tan(vertical_fov / 2.0);
    return {static_cast<float>(focal / aspect), 0.0f, 0.0f, 0.0f,
            0.0f, static_cast<float>(focal), 0.0f, 0.0f,
            0.0f, 0.0f, static_cast<float>((far_plane + near_plane) / (near_plane - far_plane)), -1.0f,
            0.0f, 0.0f, static_cast<float>(2.0 * far_plane * near_plane / (near_plane - far_plane)), 0.0f};
}

GLuint compile_shader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    if (shader == 0) {
        std::cerr << "Could not create an OpenGL shader.\n";
        return 0;
    }
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled != GL_TRUE) {
        GLint length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(length), '\0');
        glGetShaderInfoLog(shader, length, nullptr, log.data());
        std::cerr << (type == GL_VERTEX_SHADER ? "Vertex" : "Fragment")
                  << " shader compilation failed:\n" << log.c_str() << '\n';
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

GLuint link_program(const char* vertex_source, const char* fragment_source) {
    const GLuint vertex = compile_shader(GL_VERTEX_SHADER, vertex_source);
    if (vertex == 0) {
        return 0;
    }
    const GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    if (fragment == 0) {
        glDeleteShader(vertex);
        return 0;
    }
    GLuint program = glCreateProgram();
    if (program == 0) {
        std::cerr << "Could not create an OpenGL shader program.\n";
    } else {
        glAttachShader(program, vertex);
        glAttachShader(program, fragment);
        glLinkProgram(program);
        GLint linked = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &linked);
        if (linked != GL_TRUE) {
            GLint length = 0;
            glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
            std::string log(static_cast<std::size_t>(length), '\0');
            glGetProgramInfoLog(program, length, nullptr, log.data());
            std::cerr << "Shader program linking failed:\n" << log.c_str() << '\n';
            glDeleteProgram(program);
            program = 0;
        }
    }
    // The linked program retains its executable; shader objects are no longer needed.
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    return program;
}

GLuint create_lit_program() {
    constexpr const char* vertex_source = R"glsl(#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec3 a_normal;
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec3 world_position;
out vec3 world_normal;
void main() {
    vec4 world_point = u_model * vec4(a_position, 1.0);
    world_position = world_point.xyz;
    world_normal = mat3(u_model) * a_normal;
    gl_Position = u_projection * u_view * world_point;
}
)glsl";
    constexpr const char* fragment_source = R"glsl(#version 330 core
out vec4 fragment_color;
in vec3 world_position;
in vec3 world_normal;
uniform vec3 u_light_position;
uniform vec3 u_view_position;
void main() {
    const vec3 albedo = vec3(0.42, 0.58, 0.70);
    const float ambient = 0.15;
    const float shininess = 32.0;
    const float specular_strength = 0.4;
    vec3 normal = normalize(world_normal);
    vec3 light_direction = normalize(u_light_position - world_position);
    float diffuse = max(dot(normal, light_direction), 0.0);
    float specular = 0.0;
    if (diffuse > 0.0) {
        vec3 view_direction = normalize(u_view_position - world_position);
        vec3 half_sum = light_direction + view_direction;
        float half_length_squared = dot(half_sum, half_sum);
        if (half_length_squared > 0.0) {
            vec3 half_direction = half_sum * inversesqrt(half_length_squared);
            specular = pow(max(dot(normal, half_direction), 0.0), shininess);
        }
    }
    fragment_color = vec4(albedo * (ambient + diffuse) + vec3(specular_strength * specular), 1.0);
}
)glsl";
    return link_program(vertex_source, fragment_source);
}

GLuint create_debug_program() {
    return link_program(R"glsl(#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec3 a_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec3 debug_color;
void main() {
    gl_Position = u_projection * u_view * vec4(a_position, 1.0);
    debug_color = a_color;
}
)glsl", R"glsl(#version 330 core
in vec3 debug_color;
out vec4 fragment_color;
void main() {
    fragment_color = vec4(debug_color, 1.0);
}
)glsl");
}

} // namespace

int main() {
    glfwSetErrorCallback([](int code, const char* description) {
        std::cerr << "GLFW error " << code << ": " << description << '\n';
    });
    if (glfwInit() != GLFW_TRUE) {
        std::cerr << "GLFW initialization failed.\n";
        return EXIT_FAILURE;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_DEPTH_BITS, 24);
    GLFWwindow* window = glfwCreateWindow(800, 600, "Buro Viewer", nullptr, nullptr);
    if (window == nullptr) {
        std::cerr << "Could not create an OpenGL 3.3 Core window.\n";
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(window);
    const int version = gladLoadGL(glfwGetProcAddress);
    if (version == 0 || !GLAD_GL_VERSION_3_3) {
        std::cerr << "GLAD initialization failed or OpenGL 3.3 is unavailable.\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    std::cout << "OpenGL " << glGetString(GL_VERSION) << '\n';
    glfwSwapInterval(1);
    // Keep a short press available until glfwGetKey reads it between frames.
    glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_TRUE);

    int width = 0, height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    glViewport(0, 0, width, height);
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow*, int framebuffer_width, int framebuffer_height) {
        glViewport(0, 0, framebuffer_width, framebuffer_height);
    });

    const GLuint program = create_lit_program();
    if (program == 0) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    const GLint model_location = glGetUniformLocation(program, "u_model");
    const GLint view_location = glGetUniformLocation(program, "u_view");
    const GLint projection_location = glGetUniformLocation(program, "u_projection");
    const GLint light_position_location = glGetUniformLocation(program, "u_light_position");
    const GLint view_position_location = glGetUniformLocation(program, "u_view_position");
    if (model_location < 0 || view_location < 0 || projection_location < 0 ||
        light_position_location < 0 || view_position_location < 0) {
        std::cerr << "The linked shader program is missing a required uniform.\n";
        glDeleteProgram(program);
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    if (vao == 0 || vbo == 0) {
        std::cerr << "Could not create the viewer VAO/VBO.\n";
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
        glDeleteProgram(program);
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    GLsizei box_count, sphere_count, capsule_count;
    {
        // Six outward-CCW faces, two triangles each, unit side length. No indices.
        constexpr std::array<viewer::Vertex, 36> box{{
            // +Z
            {-0.5f, -0.5f,  0.5f,   0,  0,  1},
             {0.5f, -0.5f,  0.5f,   0,  0,  1},
             {0.5f,  0.5f,  0.5f,   0,  0,  1},
            {-0.5f, -0.5f,  0.5f,   0,  0,  1},
             {0.5f,  0.5f,  0.5f,   0,  0,  1},
            {-0.5f,  0.5f,  0.5f,   0,  0,  1},
            // -Z
             {0.5f, -0.5f, -0.5f,   0,  0, -1},
            {-0.5f, -0.5f, -0.5f,   0,  0, -1},
            {-0.5f,  0.5f, -0.5f,   0,  0, -1},
             {0.5f, -0.5f, -0.5f,   0,  0, -1},
            {-0.5f,  0.5f, -0.5f,   0,  0, -1},
             {0.5f,  0.5f, -0.5f,   0,  0, -1},
            // +X
             {0.5f, -0.5f,  0.5f,   1,  0,  0},
             {0.5f, -0.5f, -0.5f,   1,  0,  0},
             {0.5f,  0.5f, -0.5f,   1,  0,  0},
             {0.5f, -0.5f,  0.5f,   1,  0,  0},
             {0.5f,  0.5f, -0.5f,   1,  0,  0},
             {0.5f,  0.5f,  0.5f,   1,  0,  0},
            // -X
            {-0.5f, -0.5f, -0.5f,  -1,  0,  0},
            {-0.5f, -0.5f,  0.5f,  -1,  0,  0},
            {-0.5f,  0.5f,  0.5f,  -1,  0,  0},
            {-0.5f, -0.5f, -0.5f,  -1,  0,  0},
            {-0.5f,  0.5f,  0.5f,  -1,  0,  0},
            {-0.5f,  0.5f, -0.5f,  -1,  0,  0},
            // +Y
            {-0.5f,  0.5f,  0.5f,   0,  1,  0},
             {0.5f,  0.5f,  0.5f,   0,  1,  0},
             {0.5f,  0.5f, -0.5f,   0,  1,  0},
            {-0.5f,  0.5f,  0.5f,   0,  1,  0},
             {0.5f,  0.5f, -0.5f,   0,  1,  0},
            {-0.5f,  0.5f, -0.5f,   0,  1,  0},
            // -Y
            {-0.5f, -0.5f, -0.5f,   0, -1,  0},
             {0.5f, -0.5f, -0.5f,   0, -1,  0},
             {0.5f, -0.5f,  0.5f,   0, -1,  0},
            {-0.5f, -0.5f, -0.5f,   0, -1,  0},
             {0.5f, -0.5f,  0.5f,   0, -1,  0},
            {-0.5f, -0.5f,  0.5f,   0, -1,  0},
        }};
        constexpr int segments = 32, hemisphere_divisions = 8;
        std::vector<viewer::Vertex> vertices;
        // 36 box vertices, then two curved meshes with one extra cylinder band.
        vertices.reserve(box.size() + 6 * segments * (4 * hemisphere_divisions - 1));
        vertices.insert(vertices.end(), box.begin(), box.end());
        box_count = static_cast<GLsizei>(vertices.size());
        viewer::append_sphere(vertices, physics::geometry::Sphere{viewer::sphere_radius}, segments, 2 * hemisphere_divisions);
        sphere_count = static_cast<GLsizei>(vertices.size()) - box_count;
        viewer::append_capsule(vertices, physics::geometry::Capsule{0.48, 0.48}, segments, hemisphere_divisions);
        capsule_count = static_cast<GLsizei>(vertices.size()) - box_count - sphere_count;
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(viewer::Vertex)),
                     vertices.data(), GL_STATIC_DRAW);
    }
    constexpr GLsizei vertex_stride = sizeof(viewer::Vertex);
    static_assert(offsetof(viewer::Vertex, px) == 0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, vertex_stride, nullptr);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, vertex_stride,
                          reinterpret_cast<const void*>(offsetof(viewer::Vertex, nx)));
    glEnableVertexAttribArray(1);
    glUseProgram(program);
    glUniform3f(light_position_location, 2.5f, 3.5f, 4.0f);
    glClearColor(0.07f, 0.09f, 0.13f, 1.0f);
    glEnable(GL_DEPTH_TEST);

    const GLuint debug_program = create_debug_program();
    const GLint debug_view = debug_program ? glGetUniformLocation(debug_program, "u_view") : -1;
    const GLint debug_projection = debug_program ? glGetUniformLocation(debug_program, "u_projection") : -1;
    GLuint debug_vao = 0, debug_vbo = 0;
    glGenVertexArrays(1, &debug_vao);
    glGenBuffers(1, &debug_vbo);
    int result = EXIT_SUCCESS;
    if (debug_view < 0 || debug_projection < 0 || debug_vao == 0 || debug_vbo == 0) {
        std::cerr << "Could not initialize the collision debug draw pass.\n";
        result = EXIT_FAILURE;
    } else {
        glBindVertexArray(debug_vao);
        glBindBuffer(GL_ARRAY_BUFFER, debug_vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(viewer::DebugLines::vertices), nullptr, GL_DYNAMIC_DRAW);
        constexpr GLsizei debug_stride = sizeof(viewer::DebugVertex);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, debug_stride, nullptr);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, debug_stride,
                              reinterpret_cast<const void*>(offsetof(viewer::DebugVertex, red)));
        glEnableVertexAttribArray(1);
        if (glGetError() != GL_NO_ERROR) {
            std::cerr << "Could not allocate or configure the collision debug buffer.\n";
            result = EXIT_FAILURE;
        }
    }

    int pending_mode = 0;
    glfwSetWindowUserPointer(window, &pending_mode);
    glfwSetKeyCallback(window, [](GLFWwindow* target, int key, int, int action, int) {
        if (action == GLFW_PRESS && (key == GLFW_KEY_1 || key == GLFW_KEY_2 || key == GLFW_KEY_3)) {
            *static_cast<int*>(glfwGetWindowUserPointer(target)) = key;
        }
    });
    const physics::geometry::ConvexShape shape_a = physics::geometry::Box{{0.5, 0.5, 0.5}};
    const physics::geometry::ConvexShape shape_b = physics::geometry::Sphere{viewer::sphere_radius};
    bool live = true;
    double next_title_time = 0.0;
    double azimuth = 0.0;
    double elevation = 25.0 * std::numbers::pi / 180.0;
    auto demo = viewer::make_demo();
    double distance = 6.5;
    double previous_time = glfwGetTime();

    while (result == EXIT_SUCCESS && glfwWindowShouldClose(window) == GLFW_FALSE) {
        glfwPollEvents();
        const double now = glfwGetTime();
        const double elapsed = now - previous_time;
        previous_time = now;
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
        if (glfwWindowShouldClose(window) == GLFW_TRUE) {
            break;
        }
        glfwGetFramebufferSize(window, &width, &height);
        if (width <= 0 || height <= 0 || glfwGetWindowAttrib(window, GLFW_ICONIFIED) == GLFW_TRUE) {
            glfwWaitEvents();
            previous_time = glfwGetTime();
            continue;
        }
        // Speeds are radians/second and world units/second, independent of FPS.
        const double horizontal = (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS ? 1.0 : 0.0) -
                                  (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS ? 1.0 : 0.0);
        const double vertical = (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS ? 1.0 : 0.0) -
                                (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS ? 1.0 : 0.0);
        const double zoom = (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS ? 1.0 : 0.0) -
                            (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS ? 1.0 : 0.0);
        azimuth += horizontal * 1.1 * elapsed;
        elevation = std::clamp(elevation + vertical * 1.1 * elapsed, -1.4, 1.4);
        distance = std::max(3.0, distance + zoom * 2.0 * elapsed);

        const int selected_mode = std::exchange(pending_mode, 0);
        if (selected_mode != 0) {
            live = selected_mode == GLFW_KEY_1;
            demo = viewer::make_demo();
            if (!live) {
                demo.box.body.position = {-1.4, 0.0, 0.0};
                demo.sphere.body.position = {-1.4 + (selected_mode == GLFW_KEY_2 ? 1.8 : 1.0), 0.1, 0.1};
                demo.box.previous_pose = {demo.box.body.position, demo.box.body.orientation};
                demo.sphere.previous_pose = {demo.sphere.body.position, demo.sphere.body.orientation};
            }
        } else if (live) {
            if (const char* failed_body = viewer::advance_frame(demo, elapsed)) {
                std::cerr << "Rigid-body integration failed for the " << failed_body << ".\n";
                result = EXIT_FAILURE;
                break;
            }
        } else {
            const int slide = (glfwGetKey(window, GLFW_KEY_L) == GLFW_PRESS) -
                              (glfwGetKey(window, GLFW_KEY_J) == GLFW_PRESS);
            auto& sphere = demo.sphere;
            sphere.body.position.x = std::clamp(sphere.body.position.x + 0.65 * slide * std::min(elapsed, 0.1),
                                                demo.box.body.position.x + 0.75, 0.65);
            sphere.previous_pose.translation = sphere.body.position;
        }
        const double alpha = demo.accumulator / viewer::fixed_dt;
        const Vec3 eye{distance * std::cos(elevation) * std::sin(azimuth), distance * std::sin(elevation),
                       distance * std::cos(elevation) * std::cos(azimuth)};
        const auto box_pose = viewer::render_pose(demo.box, alpha);
        const auto sphere_pose = viewer::render_pose(demo.sphere, alpha);
        const auto query = viewer::query_collision(shape_a, shape_b, box_pose, sphere_pose);
        const auto lines = viewer::collision_lines(query, box_pose);
        if (selected_mode != 0 || now >= next_title_time) {
            glfwSetWindowTitle(window, viewer::collision_title(query).data());
            next_title_time = now + 0.15;
        }
        const Mat4 box_model = model_matrix(box_pose);
        const Mat4 sphere_model = model_matrix(sphere_pose);
        const Mat4 capsule_model = model_matrix(viewer::render_pose(demo.capsule, alpha));
        const Mat4 view_upload = view_matrix(eye);
        const Mat4 projection_upload = projection_matrix(static_cast<double>(width) / height);
        glUseProgram(program);
        glBindVertexArray(vao);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUniformMatrix4fv(view_location, 1, GL_FALSE, view_upload.data());
        glUniformMatrix4fv(projection_location, 1, GL_FALSE, projection_upload.data());
        glUniform3f(view_position_location, static_cast<float>(eye.x), static_cast<float>(eye.y),
                    static_cast<float>(eye.z));
        glUniformMatrix4fv(model_location, 1, GL_FALSE, box_model.data());
        glDrawArrays(GL_TRIANGLES, 0, box_count);
        glUniformMatrix4fv(model_location, 1, GL_FALSE, sphere_model.data());
        glDrawArrays(GL_TRIANGLES, box_count, sphere_count);
        glUniformMatrix4fv(model_location, 1, GL_FALSE, capsule_model.data());
        glDrawArrays(GL_TRIANGLES, box_count + sphere_count, capsule_count);
        if (lines.count != 0) {
            glDisable(GL_DEPTH_TEST);
            glUseProgram(debug_program);
            glBindVertexArray(debug_vao);
            // The debug VBO remains bound; the lit VAO retains its own attribute buffers.
            glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(lines.count * sizeof(viewer::DebugVertex)),
                            lines.vertices.data());
            glUniformMatrix4fv(debug_view, 1, GL_FALSE, view_upload.data());
            glUniformMatrix4fv(debug_projection, 1, GL_FALSE, projection_upload.data());
            glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(lines.count));
            glEnable(GL_DEPTH_TEST);
        }
        glfwSwapBuffers(window);
    }

    // GPU resources must be released while their context is still current.
    glUseProgram(0);
    glDeleteBuffers(1, &debug_vbo);
    glDeleteVertexArrays(1, &debug_vao);
    glDeleteProgram(debug_program);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(program);
    glfwDestroyWindow(window);
    glfwTerminate();
    return result;
}
