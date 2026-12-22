-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local name = "snowmoon.backend.cuda.tiled_attention_source"
local source = require(name)

local function replace(pattern, replacement)
    local count
    source, count = source:gsub(pattern, replacement)
    assert(count == 1, "query register benchmark source no longer matches: " .. pattern)
end

-- Keep the four MMA steps in a loop when dQ uses resident query fragments.
replace("__device__ Fragment dot_tile%(Matrix left, Matrix right_transposed",
    "template<bool Unroll = true>\n__device__ Fragment dot_tile(Matrix left, Matrix right_transposed")
replace("__device__ Fragment dot_tile%(const DotInput& left",
    "template<bool Unroll = true>\n__device__ Fragment dot_tile(const DotInput& left")
replace("__device__ Fragment dot_tile%(Matrix left, const DotRight& right",
    "template<bool Unroll = true>\n__device__ Fragment dot_tile(Matrix left, const DotRight& right")
replace("#pragma unroll\n(    for %(int block = 0; block < head_width / 16; %+%+block%) %{\n        result = multiply%(left%.block)",
    "#pragma unroll (Unroll ? 4 : 1)\n%1")
replace("template<typename Input, typename Right>\n__device__ SoftmaxGradient softmax_gradient_tile%(",
    "template<bool Unroll = true, typename Input, typename Right>\n__device__ SoftmaxGradient softmax_gradient_tile(")
replace("const Fragment score = dot_tile%(query, kt, column, warp%);",
    "const Fragment score = dot_tile<Unroll>(query, kt, column, warp);")
replace("const Fragment dp = dot_tile%(dy, vt, column, warp%);",
    "const Fragment dp = dot_tile<Unroll>(dy, vt, column, warp);")
replace("softmax_gradient_tile%(args, group, q0, k0, half %* 8,\n",
    "softmax_gradient_tile<KeyValue>(args, group, q0, k0, half * 8,\n")

package.loaded[name] = source
return source
