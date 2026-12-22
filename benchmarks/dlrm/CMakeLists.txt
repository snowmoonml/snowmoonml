# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)
project(snowmoon_dlrm_reference LANGUAGES CXX)

find_package(Torch CONFIG REQUIRED)
add_executable(dlrm-reference libtorch.cpp)
target_compile_features(dlrm-reference PRIVATE cxx_std_17)
set_target_properties(dlrm-reference PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(dlrm-reference PRIVATE ${TORCH_LIBRARIES})
