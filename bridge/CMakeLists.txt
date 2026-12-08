if(NOT UNIX)
    message(FATAL_ERROR "The SnowMoon bridge currently requires a POSIX host")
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

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    web/index.html web/notebook.js)
file(READ web/index.html NOTEBOOK_HTML)
file(READ web/notebook.js NOTEBOOK_JS)
configure_file(assets.hpp.in assets.hpp @ONLY)

add_executable(snowmoon-bridge main.cpp kernel_session.cpp jupyter_wire.cpp)
target_compile_features(snowmoon-bridge PRIVATE cxx_std_17)
target_include_directories(snowmoon-bridge PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(snowmoon-bridge PRIVATE civetweb-c-library xeus xeus-zmq libzmq OpenSSL::Crypto)
add_dependencies(snowmoon-bridge snowmoon-kernel)
set_target_properties(snowmoon-bridge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
