-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
assert(#arg >= 2, "usage: luajit scripts/qualify_candidate.lua CANDIDATE OUTPUT [VERIFY_ARGS ...]")

local function quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local function run(command)
    assert(os.execute(command) == 0, "qualification command failed: " .. command)
end

local function read(path)
    return files.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end

local candidate = files.absolute(arg[1])
local output = files.destination(arg[2])
local root = files.absolute(".")
local docs_root = os.getenv("SNOWMOON_DOCS_ROOT")
if not docs_root or docs_root == "" then docs_root = "../snowmoon-docs" end
local docs_dependencies = docs_root .. "/node_modules"
local manifest_text = read(candidate .. "/candidate.json")
local manifest = json.decode(manifest_text)
assert(type(manifest) == "table" and manifest.format == 1, "unsupported candidate manifest format")
local checksum = os.execute("command -v sha256sum >/dev/null 2>&1") == 0 and "sha256sum" or "shasum -a 256"

run("mkdir -- " .. quote(output))
local archives = output .. "/archives"
run("mkdir -- " .. quote(archives))
files.atomic_write(archives .. "/candidate.json", function(file) assert(file:write(manifest_text)) end, false)

local function stage(name)
    local record = manifest[name]
    local filename = name .. ".tar.gz"
    assert(type(record) == "table" and record.archive == filename and type(record.dirty) == "boolean"
        and type(record.revision) == "string" and record.revision:match("^%x+$")
        and (#record.revision == 40 or #record.revision == 64)
        and type(record.sha256) == "string" and #record.sha256 == 64 and record.sha256:match("^%x+$"),
        "invalid candidate manifest entry for " .. name)
    local archive = archives .. "/" .. filename
    run("cp -- " .. quote(candidate .. "/" .. filename) .. " " .. quote(archive))
    local digest = files.with_open_file(assert(io.popen(checksum .. " < " .. quote(archive), "r")), function(file)
        return assert(file:read("*a")):match("^(%x+)")
    end)
    assert(digest == record.sha256, "candidate " .. name .. " archive checksum mismatch")
    return archive
end

local function extract(name, archive)
    local path = output .. "/" .. name
    run("mkdir -- " .. quote(path))
    run("tar -xzf " .. quote(archive) .. " -C " .. quote(path))
    return path, manifest[name].revision .. (manifest[name].dirty and "-dirty" or "")
end

local engine_archive = stage("engine")
local docs_archive = stage("docs")
local engine, engine_revision = extract("engine", engine_archive)
local docs, docs_revision = extract("docs", docs_archive)
local revision = assert(read(engine .. "/third-party/luajit.commit"):match("^(%x+)%s*$"))
local luajit = "build/luajit/" .. revision
assert(files.exists(root .. "/" .. luajit .. "/install/.ready"),
    "the candidate's pinned LuaJIT build is missing from the source checkout")
run("mkdir -p -- " .. quote(engine .. "/build/luajit"))
run("ln -s -- " .. quote(root .. "/" .. luajit) .. " " .. quote(engine .. "/" .. luajit))
if files.is_directory(docs_dependencies) then
    run("ln -s -- " .. quote(files.absolute(docs_dependencies)) .. " " .. quote(docs .. "/node_modules"))
end

local options = {}
local profile = os.getenv("SNOWMOON_QUALIFICATION_PROFILE")
if profile and profile ~= "" then options = { "--profile", quote(profile) } end
for index = 3, #arg do
    assert(arg[index] ~= "--evidence", "qualification stores logs in OUTPUT/logs")
    options[#options + 1] = quote(arg[index])
end
if #options == 0 then options = { "--full", "--release", "--pretrained" } end
local function source_input(env, default)
    local path = os.getenv(env)
    if not path or path == "" then path = default end
    if path:sub(1, 1) ~= "/" then path = root .. "/" .. path end
    return quote(path)
end
run("cd " .. quote(engine) .. " && SNOWMOON_DOCS_ROOT=" .. quote(docs)
    .. " SNOWMOON_ENGINE_REVISION=" .. quote(engine_revision)
    .. " SNOWMOON_DOCS_REVISION=" .. quote(docs_revision)
    .. " SNOWMOON_CANDIDATE_MANIFEST=" .. quote(archives .. "/candidate.json")
    .. " RELEASE_CORPUS=" .. source_input("RELEASE_CORPUS", "build/tiny-shakespeare.txt")
    .. " SNOWMOON_TINYSTORIES_DIR=" .. source_input("SNOWMOON_TINYSTORIES_DIR", "build/pretrained/tinystories-1m")
    .. " sh scripts/verify.sh --evidence "
    .. quote(output .. "/logs") .. " " .. table.concat(options, " "))
