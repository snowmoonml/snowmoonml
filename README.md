# SnowMoon Engine

A native LuaJIT kernel derived from xeus-lua at upstream commit
`757dc51`. The launcher and interpreter are adapted locally under the
upstream BSD-3-Clause license. The interpreter uses the LuaJIT C API.

## Local build

Install a C++17 compiler, CMake 3.24+, LuaJIT 2.1, xeus 6.2+, and
xeus-zmq 4.x. If your dependencies live outside standard search paths,
pass their installation prefix to CMake.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/dependencies
cmake --build build
ctest --test-dir build --output-on-failure
```

The kernel entry point is `build/snowmoon-kernel -f connection.json`.
The client provides a standard Jupyter connection file.

Each process owns one persistent LuaJIT state. `print`, `io.write`,
`io.stdout:write` and `io.stderr:write` publish notebook streams. Syntax
and runtime errors are sent back as error replies. Execution uses Lua
chunks, and any cell that needs output can call `print`. Stdin, completion,
and interrupts are outside the current scope.

The C++ test runner sends requests to the same xeus interpreter class the
kernel uses. Lua fixtures contain the language-level assertions.

## Rich output

Call `snowmoon.display(mime_type, payload)` in a cell. JSON is parsed into
structured Jupyter output. For images, the payload is an already base64-encoded
PNG or JPEG. A client can choose how to render the output.

```lua
snowmoon.display("application/json", [[{"kind":"line","values":[3,2,1]}]])
-- snowmoon.display("image/png", base64_png)
```
