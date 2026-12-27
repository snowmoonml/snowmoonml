-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local movement = require("snowmoon.ops.composites.movement")
local tensor = require("snowmoon.core.tensor")
local transforms = require("snowmoon.ops.composites.transforms")
local activations = require("snowmoon.ops.composites.activations")
local registry = require("snowmoon.ops.registry")

local inplace = {}

local function tensor_input(value, name)
    assert(tensor.state(value), name .. " expects a tensor")
    return value
end

local function in_place_result(input, result, name)
    tensor_input(input, name)
    return input:copy_(result)
end

function inplace.nan_to_num_(input, options)
    local result = transforms.nan_to_num(input, options)
    return in_place_result(input, result, "nan_to_num_")
end

function inplace.clamp_(input, minimum, maximum)
    local result = transforms.clamp(input, minimum, maximum)
    return in_place_result(input, result, "clamp_")
end

function inplace.clamp_min_(input, minimum)
    local result = transforms.clamp_min(input, minimum)
    return in_place_result(input, result, "clamp_min_")
end

function inplace.clamp_max_(input, maximum)
    local result = transforms.clamp_max(input, maximum)
    return in_place_result(input, result, "clamp_max_")
end

function inplace.remainder_(input, divisor)
    local result = transforms.remainder(input, divisor)
    return in_place_result(input, result, "remainder_")
end

function inplace.fmod_(input, divisor)
    local result = transforms.fmod(input, divisor)
    return in_place_result(input, result, "fmod_")
end

function inplace.fill_(input, value)
    tensor_input(input, "fill_")
    assert(type(value) == "number" or type(value) == "boolean",
        "fill_ value must be a scalar number or boolean")
    return input:copy_(tensor.full_like(input, value))
end

function inplace.zero_(input)
    return inplace.fill_(input, 0)
end

function inplace.masked_fill_(input, mask, value)
    local result = transforms.masked_fill(input, mask, value)
    return in_place_result(input, result, "masked_fill_")
end

function inplace.masked_scatter_(input, mask, source)
    local result = transforms.masked_scatter(input, mask, source)
    return in_place_result(input, result, "masked_scatter_")
end

local function unary_inplace(name, transform)
    return function(input)
        local result = transform(input)
        return in_place_result(input, result, name)
    end
end

inplace.relu_ = unary_inplace("relu_", activations.relu)
inplace.sigmoid_ = unary_inplace("sigmoid_", activations.sigmoid)
inplace.tanh_ = unary_inplace("tanh_", activations.tanh)
inplace.exp_ = unary_inplace("exp_", function(value) return registry.call("exp", value) end)
inplace.log_ = unary_inplace("log_", function(value) return registry.call("log", value) end)
inplace.sqrt_ = unary_inplace("sqrt_", function(value) return registry.call("sqrt", value) end)
inplace.abs_ = unary_inplace("abs_", function(value) return registry.call("abs", value) end)
inplace.neg_ = unary_inplace("neg_", function(value) return registry.call("neg", value) end)

function inplace.logical_not_(input)
    local result = transforms.logical_not(input)
    return in_place_result(input, result, "logical_not_")
end

function inplace.square_(input)
    local result = transforms.square(input)
    return in_place_result(input, result, "square_")
end

function inplace.rsqrt_(input)
    local result = transforms.rsqrt(input)
    return in_place_result(input, result, "rsqrt_")
end

function inplace.floor_(input)
    local result = transforms.floor(input)
    return in_place_result(input, result, "floor_")
end

function inplace.ceil_(input)
    local result = transforms.ceil(input)
    return in_place_result(input, result, "ceil_")
end

function inplace.trunc_(input)
    local result = transforms.trunc(input)
    return in_place_result(input, result, "trunc_")
end

function inplace.round_(input)
    local result = transforms.round(input)
    return in_place_result(input, result, "round_")
end

function inplace.frac_(input)
    local result = transforms.frac(input)
    return in_place_result(input, result, "frac_")
end

function inplace.log2_(input)
    local result = transforms.log2(input)
    return in_place_result(input, result, "log2_")
end

function inplace.log10_(input)
    local result = transforms.log10(input)
    return in_place_result(input, result, "log10_")
end

function inplace.reciprocal_(input)
    local result = transforms.reciprocal(input)
    return in_place_result(input, result, "reciprocal_")
end

function inplace.deg2rad_(input)
    local result = transforms.deg2rad(input)
    return in_place_result(input, result, "deg2rad_")
end

function inplace.rad2deg_(input)
    local result = transforms.rad2deg(input)
    return in_place_result(input, result, "rad2deg_")
end

function inplace.copysign_(input, other)
    local result = transforms.copysign(input, other)
    return in_place_result(input, result, "copysign_")
end

function inplace.heaviside_(input, values)
    local result = transforms.heaviside(input, values)
    return in_place_result(input, result, "heaviside_")
end

function inplace.xlogy_(input, other)
    local result = transforms.xlogy(input, other)
    return in_place_result(input, result, "xlogy_")
end

function inplace.logical_and_(input, other)
    local result = transforms.logical_and(input, other)
    return in_place_result(input, result, "logical_and_")
end

function inplace.logical_or_(input, other)
    local result = transforms.logical_or(input, other)
    return in_place_result(input, result, "logical_or_")
end

function inplace.logical_xor_(input, other)
    local result = transforms.logical_xor(input, other)
    return in_place_result(input, result, "logical_xor_")
end

function inplace.hypot_(input, other)
    local result = transforms.hypot(input, other)
    return in_place_result(input, result, "hypot_")
end

function inplace.lerp_(start, finish, weight)
    local result = transforms.lerp(start, finish, weight)
    return in_place_result(start, result, "lerp_")
end

function inplace.addcmul_(input, tensor1, tensor2, value)
    local result = transforms.addcmul(input, tensor1, tensor2, value)
    return in_place_result(input, result, "addcmul_")
end

function inplace.addcdiv_(input, tensor1, tensor2, value)
    local result = transforms.addcdiv(input, tensor1, tensor2, value)
    return in_place_result(input, result, "addcdiv_")
end

function inplace.sign_(input)
    local result = transforms.sign(input)
    return in_place_result(input, result, "sign_")
end

function inplace.tril_(input, diagonal)
    local result = movement.tril(input, diagonal)
    return in_place_result(input, result, "tril_")
end

function inplace.triu_(input, diagonal)
    local result = movement.triu(input, diagonal)
    return in_place_result(input, result, "triu_")
end

return inplace
