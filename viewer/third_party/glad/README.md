# Generated GLAD2 loader

Generated with [GLAD 2.0.8](https://github.com/Dav1dde/glad/releases/tag/v2.0.8):

```sh
python -m glad --api gl:core=3.3 --extensions "" --out-path viewer/third_party/glad --reproducible c
```

This selects OpenGL 3.3 Core, zero extensions, and no built-in loader. GLFW's
`glfwGetProcAddress` supplies function addresses to `gladLoadGL`. The reproducible
option uses the generator's bundled Khronos specification. Only generated
`src/gl.c`, `include/glad/gl.h`, and `include/KHR/khrplatform.h` are needed to build;
Python and the generator are not build dependencies.
One whitespace-only line in generated `gl.c` is trimmed for a clean Git diff.

The original GLAD license notices are in `LICENSE`. Generated code carries
`SPDX-License-Identifier: (WTFPL OR CC0-1.0) AND Apache-2.0`; use the CC0 option.
See `LICENSE-CC0` and `LICENSE-APACHE`. The Khronos platform header retains its
permission notice in the file. GLFW 3.5.1 is fetched separately from its official
repository; its zlib/libpng-style license remains in the fetched `LICENSE.md`.
