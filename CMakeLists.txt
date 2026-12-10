cmake_minimum_required(VERSION 3.24)
project(snowmoon-engine LANGUAGES C CXX)

set(luajit_pin "${CMAKE_CURRENT_SOURCE_DIR}/third-party/luajit.commit")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${luajit_pin}")
file(STRINGS "${luajit_pin}" luajit_revision LIMIT_COUNT 1)
set(luajit_prefix "${CMAKE_CURRENT_SOURCE_DIR}/build/luajit/${luajit_revision}/install")
if(NOT EXISTS "${luajit_prefix}/.ready")
    message(FATAL_ERROR "Run make luajit from the repository root before building the kernel.")
endif()
find_library(snowmoon_luajit_library NAMES luajit-5.1 PATHS "${luajit_prefix}/lib"
    NO_DEFAULT_PATH NO_CACHE REQUIRED)

find_package(xeus 6.2 REQUIRED)
find_package(xeus-zmq 4 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GD REQUIRED IMPORTED_TARGET gdlib)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(tensor_preview_source "${CMAKE_CURRENT_SOURCE_DIR}/kernel/tensor_preview.lua")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${tensor_preview_source}")
file(READ "${tensor_preview_source}" SNOWMOON_TENSOR_PREVIEW)
configure_file(kernel/lua_assets.hpp.in kernel/lua_assets.hpp @ONLY)

add_library(snowmoon-interpreter STATIC
    kernel/interpreter.cpp kernel/display.cpp kernel/line_plot.c kernel/results.cpp kernel/widgets.cpp)
target_compile_features(snowmoon-interpreter PUBLIC cxx_std_17 PRIVATE c_std_99)
target_include_directories(snowmoon-interpreter PUBLIC kernel PRIVATE
    "${luajit_prefix}/include/luajit-2.1" "${CMAKE_CURRENT_BINARY_DIR}/kernel")
target_link_libraries(snowmoon-interpreter PUBLIC xeus PRIVATE "${snowmoon_luajit_library}" PkgConfig::GD OpenSSL::Crypto)

add_executable(snowmoon-kernel kernel/main.cpp)
target_link_libraries(snowmoon-kernel PRIVATE snowmoon-interpreter xeus-zmq)

option(SNOWMOON_BUILD_BRIDGE "Build the local browser bridge" OFF)
if(SNOWMOON_BUILD_BRIDGE)
    add_subdirectory(bridge)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(engine-spec test/engine_spec.cpp)
    target_link_libraries(engine-spec PRIVATE snowmoon-interpreter)
    add_test(NAME engine-spec COMMAND engine-spec "${CMAKE_CURRENT_SOURCE_DIR}/test/cells")
endif()
