if(NOT UNIX)
    message(FATAL_ERROR "The Snowmoon bridge currently requires a POSIX host")
endif()

include(FetchContent)
# CivetWeb 1.16 declares a CMake policy version removed in CMake 4.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.10)
endif()
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(CIVETWEB_BUILD_TESTING OFF)
set(CIVETWEB_ENABLE_SERVER_EXECUTABLE OFF)
set(CIVETWEB_ENABLE_SSL OFF)
set(CIVETWEB_ENABLE_ASAN OFF)
set(CIVETWEB_ENABLE_WEBSOCKETS ON)
set(CIVETWEB_DISABLE_CGI ON)
set(CIVETWEB_SERVE_NO_FILES ON)
FetchContent_Declare(civetweb
    GIT_REPOSITORY https://github.com/civetweb/civetweb.git
    GIT_TAG d7ba35bbb649209c66e582d5a0244ba988a15159
)
FetchContent_MakeAvailable(civetweb)
find_package(ZeroMQ CONFIG REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

function(read_web_asset path name)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(READ "${path}" content)
    set("${name}" "${content}" PARENT_SCOPE)
endfunction()
read_web_asset(web/index.html NOTEBOOK_HTML)
read_web_asset(web/theme.js THEME_JS)
read_web_asset(web/notebook.css NOTEBOOK_CSS)
read_web_asset(../third-party/editor-notice.txt EDITOR_NOTICE)
read_web_asset(../third-party/LICENSE-APACHE-2.0.txt APACHE_LICENSE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS web/snowmoon-logo.png)
file(READ web/snowmoon-logo.png logo_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "\\\\x\\1" NOTEBOOK_LOGO "${logo_hex}")
configure_file(assets.hpp.in assets.hpp @ONLY)

find_program(SNOWMOON_NODE node REQUIRED)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/web/node_modules/esbuild/package.json")
    message(FATAL_ERROR "Run pnpm --dir bridge/web install --frozen-lockfile before building the browser bridge.")
endif()
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/notebook_bundle.hpp"
    COMMAND "${SNOWMOON_NODE}" build.mjs "${CMAKE_CURRENT_BINARY_DIR}/notebook_bundle.hpp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/web"
    DEPENDS web/build.mjs web/package.json web/pnpm-lock.yaml web/notebook.js web/notebook-shell.tsx
        web/notebook-toolbar.tsx web/session.ts
        web/cells/cell-actions.tsx web/cells/cell-editor.tsx web/cells/editor-theme.ts web/cells/mount-cell.tsx
        web/cells/cell-output.tsx web/cells/insert-controls.tsx web/cells/markdown-editor.tsx
        web/cells/notebook-cell.tsx web/cells/run-button.tsx
        web/documents/files.ts web/documents/html.ts web/documents/ipynb.ts web/documents/output.ts web/workspace.tsx
    COMMENT "Bundling the Snowmoon frontend"
    VERBATIM
)
add_executable(snowmoon-bridge main.cpp kernel_session.cpp jupyter_wire.cpp workspace.cpp)
target_sources(snowmoon-bridge PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/notebook_bundle.hpp")
target_compile_features(snowmoon-bridge PRIVATE cxx_std_17)
target_include_directories(snowmoon-bridge PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(snowmoon-bridge PRIVATE civetweb-c-library xeus xeus-zmq libzmq OpenSSL::Crypto)
add_dependencies(snowmoon-bridge snowmoon-kernel)
set_target_properties(snowmoon-bridge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
