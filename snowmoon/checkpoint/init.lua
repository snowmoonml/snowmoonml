local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")

local components_io = require("snowmoon.checkpoint.components")

local checkpoint = {}

function checkpoint.save(path, components, options)
    capture.require_eager("saving a checkpoint")
    assert(type(path) == "string", "expected a checkpoint path")
    assert(options == nil or type(options) == "table", "expected checkpoint save options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "overwrite" and type(value) == "boolean", "invalid checkpoint option: " .. tostring(key))
    end
    local destination = checkpoint_file.destination(path)
    if not options.overwrite then checkpoint_file.require_new(destination) end
    local contents = components_io.snapshot(components)
    checkpoint_file.atomic_write(destination, function(file) components_io.write(file, contents) end,
        options.overwrite == true, true)
end

function checkpoint.load(path, components)
    capture.require_eager("loading a checkpoint")
    assert(type(path) == "string" and not path:find("\0", 1, true), "expected a checkpoint path")
    local saved = checkpoint_file.with_file(path, "rb", codec.read)
    components_io.restore(components, saved)
end

return checkpoint
