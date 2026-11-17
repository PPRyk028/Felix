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

add_executable(buro_viewer main.cpp)
target_compile_features(buro_viewer PRIVATE cxx_std_20)
target_compile_definitions(buro_viewer PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(buro_viewer PRIVATE glfw buro_glad physics_math)
if(MSVC)
    target_compile_options(buro_viewer PRIVATE /W4 /WX /permissive-)
else()
    target_compile_options(buro_viewer PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
