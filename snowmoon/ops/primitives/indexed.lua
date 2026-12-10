local cpu = require("snowmoon.backend.cpu.indexed")
local cuda = require("snowmoon.backend.cuda.indexed")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function define(name, label, by_row)
    registry.define{
        name = name, arity = 2, internal = true, mask_argument = 2, save_inputs = { 2 },
        shape = function(inputs)
            local matrix, indices = inputs[1], inputs[2]
            assert(#matrix.shape == 2, label .. " expects a matrix")
            local rows, columns = unpack(matrix.shape)
            local shape = layout.copy(indices.shape)
            if by_row then
                assert(#shape == 1 and shape[1] == rows, label .. " expects one index per row")
            else
                shape[#shape + 1] = columns
            end
            return { shape = shape, by_row = by_row, label = label,
                classes = by_row and columns or rows, width = by_row and 1 or columns }
        end,
        forward = { cpu = cpu.forward, cuda = cuda.forward },
        backward = function(g, node)
            local source = tensor.state(node.arguments[1])
            local device = source.buffer.device
            local result = tensor.empty(source.shape, device, "float32")
            local backend = device == "cuda" and cuda or cpu
            backend.backward(tensor.state(result), node.plan, tensor.state(node.arguments[2]), tensor.state(g))
            return result
        end,
    }
end

define("embedding_lookup", "Embedding index", false)
define("select_class", "cross_entropy target", true)
