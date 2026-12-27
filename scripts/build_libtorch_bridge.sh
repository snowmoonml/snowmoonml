#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
sdk=$(CDPATH= cd -- "$1" && pwd -P)
source=$2
output=$3
test -r "$sdk/include/ATen/ATen.h"
test -d "$sdk/lib"
"${CXX:-c++}" -std=c++20 -O2 -shared -fPIC -pthread \
    -I"$sdk/include" -I"$sdk/include/torch/csrc/api/include" "$source" \
    -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -ltorch -ltorch_cpu -lc10 -o "$output"
