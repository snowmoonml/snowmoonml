cmake_minimum_required(VERSION 3.24)
project(snowmoon-engine LANGUAGES CXX)

find_package(xeus 6.2 REQUIRED)
find_package(xeus-zmq 4 REQUIRED)
find_path(LUAJIT_INCLUDE_DIR luajit.h PATH_SUFFIXES luajit-2.1 REQUIRED)
find_library(LUAJIT_LIBRARY NAMES luajit-5.1 luajit REQUIRED)

add_library(snowmoon-interpreter STATIC src/interpreter.cpp src/display.cpp src/widgets.cpp)
target_compile_features(snowmoon-interpreter PUBLIC cxx_std_17)
target_include_directories(snowmoon-interpreter PUBLIC src PRIVATE "${LUAJIT_INCLUDE_DIR}")
target_link_libraries(snowmoon-interpreter PUBLIC xeus PRIVATE "${LUAJIT_LIBRARY}")

add_executable(snowmoon-kernel src/main.cpp)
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
