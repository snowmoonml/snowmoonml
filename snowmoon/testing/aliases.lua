-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local comparisons = require("snowmoon.ops.composites.comparisons")
local inspect = require("snowmoon.core.inspect")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local linear_extra = require("snowmoon.ops.composites.linear_extra")
local movement = require("snowmoon.ops.composites.movement")
local nonzero = require("snowmoon.ops.primitives.nonzero")
local normalize_nn = require("snowmoon.nn.normalize")
local random = require("snowmoon.ops.random")
local shape_ops = require("snowmoon.ops.composites.shape")
local tensor = require("snowmoon.core.tensor")
local transforms = require("snowmoon.ops.composites.transforms")

return function(api)
    api.amax = api.max
    api.amin = api.min
    api.profile = api.testing.profile
    api.profile_cuda = api.testing.profile_cuda
    api.profile_trace = api.testing.profile_trace

    for _, name in ipairs({ "eq", "lt", "le", "gt", "ge", "ne" }) do
        api[name] = comparisons[name]
        tensor.bind(name, comparisons[name])
    end
    api.greater = api.gt
    api.greater_equal = api.ge
    api.less = api.lt
    api.less_equal = api.le
    api.view = api.reshape
    api.rcp = api.reciprocal
    api.broadcast_to = api.expand
    api.normalize = normalize_nn.normalize
    tensor.bind("view", function(input, shape) return input:reshape(shape) end)
    tensor.bind("ravel", function(input) return shape_ops.flatten(input) end)
    api.ravel = function(input) return shape_ops.flatten(input) end
    api.var_mean = function(input, axis, keepdim, correction)
        return api.var(input, axis, keepdim, correction), api.mean(input, axis, keepdim)
    end
    api.std_mean = function(input, axis, keepdim, correction)
        return api.std(input, axis, keepdim, correction), api.mean(input, axis, keepdim)
    end
    api.aminmax = function(input, axis, keepdim)
        return api.amin(input, axis, keepdim), api.amax(input, axis, keepdim)
    end
    api.equal = api.eq
    api.not_equal = api.ne
    api.multiply = api.mul
    api.subtract = api.sub
    api.negative = api.neg
    api.divide = api.div
    api.true_divide = api.div
    api.power = api.pow
    api.absolute = api.abs
    api.concatenate = api.concat
    api.argwhere = nonzero
    tensor.bind("argwhere", nonzero)
    tensor.bind("cummax", movement.cummax)
    for name, handler in pairs({ addmm = linear_extra.addmm, addmv = linear_extra.addmv,
        addbmm = linear_extra.addbmm, cdist = linear_extra.cdist, tensordot = linear_extra.tensordot,
        addr = linear_extra.addr, kron = linear_extra.kron, inner = linear_extra.inner,
        ger = linear_extra.ger, mm = linear_extra.mm, mv = linear_extra.mv, bmm = linear_extra.bmm }) do
        tensor.bind(name, handler)
    end
    tensor.bind("cummin", movement.cummin)
    api.vstack = joining.vstack
    api.hstack = joining.hstack
    api.row_stack = joining.row_stack
    api.column_stack = joining.column_stack
    for name, handler in pairs({ isin = transforms.isin, amin = api.min, amax = api.max,
        absolute = api.abs, multiply = api.mul, subtract = api.sub, divide = api.div,
        true_divide = api.div, negative = api.neg, power = api.pow,
        equal = api.eq, not_equal = api.ne, greater = api.gt, greater_equal = api.ge,
        less = api.lt, less_equal = api.le, rcp = api.reciprocal, broadcast_to = api.expand,
        is_bool = inspect.is_bool, is_integer = inspect.is_integer, is_floating_point = inspect.is_floating_point,
        is_cpu = inspect.is_cpu, is_cuda = inspect.is_cuda, is_contiguous = inspect.is_contiguous,
        size = inspect.size, dim = inspect.dim, ndim = inspect.dim, stride = inspect.stride,
        offset = inspect.offset, bernoulli = random.bernoulli }) do
        tensor.bind(name, handler)
    end
    local function bind_cat(input, others, axis, options)
        local count = layout.dense_length(others, "Tensor:cat others", tensor.state)
        local tensors = { input }
        for index = 1, count do tensors[index + 1] = others[index] end
        return joining.concat(tensors, axis, options)
    end
    tensor.bind("cat", bind_cat)
    tensor.bind("concatenate", bind_cat)
    tensor.bind("allclose", function(input, other, options)
        return require("snowmoon.testing").allclose(input, other, options)
    end)
    tensor.bind("aminmax", api.aminmax)
    if api.vecdot then tensor.bind("vecdot", api.vecdot) end
    if api.matrix_transpose then tensor.bind("matrix_transpose", api.matrix_transpose) end
    tensor.bind("var_mean", api.var_mean)
    tensor.bind("std_mean", api.std_mean)

    api.where = transforms.where
    tensor.bind("where", transforms.where)
    if api.rrelu then tensor.bind("rrelu", api.rrelu) end
    tensor.bind("dropout1d", api.dropout1d)
    tensor.bind("dropout2d", api.dropout2d)
    tensor.bind("dropout3d", api.dropout3d)
    tensor.bind("resize2d", api.resize2d)
    if api.cg then tensor.bind("cg", api.cg) end
    if api.bicgstab then tensor.bind("bicgstab", api.bicgstab) end
    if api.gmres then tensor.bind("gmres", api.gmres) end
    if api.batch_norm then tensor.bind("batch_norm", api.batch_norm) end
    return api
end
