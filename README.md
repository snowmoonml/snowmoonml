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

## Run in the browser

Enable the optional C++ bridge on a POSIX host. CMake fetches a pinned
CivetWeb release for HTTP and WebSockets. The bridge exchanges signed
Jupyter messages with the kernel over ZeroMQ. The build uses the native
toolchain and requires the ZeroMQ and OpenSSL development libraries.
The browser uses a [pinned adaptation of upstream editor components](third-party/editor-notice.txt).
Node and pnpm are used to build the browser assets.

```sh
pnpm --dir bridge/web install --frozen-lockfile
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/dependencies -DSNOWMOON_BUILD_BRIDGE=ON
cmake --build build
./build/snowmoon-bridge
```

Open `http://127.0.0.1:8765`. Run the two example cells in order, or use
**Run all from scratch**. Each browser tab starts its own native LuaJIT
process on the first run. Resetting or closing the tab discards that
session. A cell that runs for more than 60 seconds ends its session.

The bridge listens on IPv4 loopback and accepts WebSockets only from
its own origin. Use it to run trusted local code. The built-in page is an
execution demo with Lua syntax highlighting, line numbers, and in-memory
cell editing. It displays JSON and images and remembers your light or
dark theme preference. Use **Shift+Enter** to
run a cell, or **Escape** then **Tab** to move focus out of a cell editor.
Editing an earlier cell marks its downstream results stale.
The browser, C++ bridge, and native LuaJIT kernel are the only runtime
components.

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

## Slider

```lua
gain = snowmoon.slider("Gain", 0, 10, 1, 3) -- label, min, max, step, initial
-- In a later cell:
print(gain:get())
gain:set(5)
```

The built-in browser frontend sends changes over a Jupyter comm and
updates its readout when Lua changes the value. Labels identify sliders
within a session, so rerunning the defining cell preserves the value.
Rerun downstream cells to use the new value.
