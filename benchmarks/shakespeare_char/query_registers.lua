local name = "snowmoon.backend.cuda.tiled_attention_source"
local source = require(name)

local function replace(pattern, replacement)
    local count
    source, count = source:gsub(pattern, replacement)
    assert(count == 1, "query register benchmark source no longer matches: " .. pattern)
end

-- Keep the four MMA iterations in a loop for dQ. The other kernels still
-- instantiate the fully unrolled implementation.
replace("__device__ Fragment dot_tile%(", "template<bool Unroll = true>\n__device__ Fragment dot_tile(")
replace("#pragma unroll\n    for %(int inner = 0; inner < head_width;",
    "#pragma unroll (Unroll ? 4 : 1)\n    for (int inner = 0; inner < head_width;")
replace("__device__ SoftmaxGradient softmax_gradient_tile%(",
    "template<bool Unroll = true>\n__device__ SoftmaxGradient softmax_gradient_tile(")
replace("const Fragment score = dot_tile%(query, kt, column, warp%);",
    "const Fragment score = dot_tile<Unroll>(query, kt, column, warp);")
replace("const Fragment dp = dot_tile%(dy, vt, column, warp%);",
    "const Fragment dp = dot_tile<Unroll>(dy, vt, column, warp);")
replace("softmax_gradient_tile%(args, group, q0, k0, half %* 8, query, kt, dy, vt, warp%)",
    "softmax_gradient_tile<KeyValue>(args, group, q0, k0, half * 8, query, kt, dy, vt, warp)")

package.loaded[name] = source
return source
