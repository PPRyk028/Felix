include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    URL https://codeload.github.com/glfw/glfw/tar.gz/refs/tags/3.5.1
    URL_HASH SHA256=5234f4f29473e9a06bc7847d8371858dd135d38466eeeaa652fdc9f8f9ff0c20
)
FetchContent_MakeAvailable(glfw)

add_library(buro_glad STATIC third_party/glad/src/gl.c)
target_include_directories(buro_glad SYSTEM PUBLIC third_party/glad/include)

add_executable(buro_viewer main.cpp mesh_geometry.cpp simulation.cpp collision_debug.cpp demo_scenes.cpp)
target_compile_features(buro_viewer PRIVATE cxx_std_20)
target_compile_definitions(buro_viewer PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(buro_viewer PRIVATE glfw buro_glad physics_dynamics physics_geometry physics_world physics_coupling)

add_executable(viewer_mesh_tests mesh_geometry_tests.cpp mesh_geometry.cpp)
target_link_libraries(viewer_mesh_tests PRIVATE physics_math)
add_test(NAME viewer_mesh_tests COMMAND viewer_mesh_tests)

add_executable(viewer_simulation_tests simulation_tests.cpp simulation.cpp)
target_link_libraries(viewer_simulation_tests PRIVATE physics_dynamics)
add_test(NAME viewer_simulation_tests COMMAND viewer_simulation_tests)

add_executable(viewer_collision_debug_tests collision_debug_tests.cpp collision_debug.cpp)
target_link_libraries(viewer_collision_debug_tests PRIVATE physics_geometry)
add_test(NAME viewer_collision_debug_tests COMMAND viewer_collision_debug_tests)

add_executable(viewer_demo_tests demo_scenes_tests.cpp demo_scenes.cpp)
target_link_libraries(viewer_demo_tests PRIVATE physics_world physics_coupling)
add_test(NAME viewer_demo_tests COMMAND viewer_demo_tests)

foreach(target IN ITEMS buro_viewer viewer_mesh_tests viewer_simulation_tests viewer_collision_debug_tests viewer_demo_tests)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endforeach()
