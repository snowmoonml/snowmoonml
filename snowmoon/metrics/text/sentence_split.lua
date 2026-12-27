-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local abbreviations = {}
for _, word in ipairs({ "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd",
    "co", "corp", "dept", "fig", "no", "vol", "p", "pp", "ed", "eds", "approx", "est", "e.g", "i.e",
    "u.s", "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun" }) do
    abbreviations[word] = true
end

local sentence_split = {}

function sentence_split.split(text, split_summaries)
    assert(type(text) == "string", "sentence split expects a string")
    if not split_summaries then
        local sentences = {}
        for line in (text .. "\n"):gmatch("([^\n]*)\n") do
            if line ~= "" then sentences[#sentences + 1] = line end
        end
        return sentences
    end
    local sentences, buffer = {}, {}
    local length = #text
    local index = 1
    local function flush()
        local sentence = table.concat(buffer):gsub("^%s+", ""):gsub("%s+$", ""):gsub("%s+", " ")
        if sentence ~= "" then sentences[#sentences + 1] = sentence end
        buffer = {}
    end
    while index <= length do
        local char = text:sub(index, index)
        if char == "." or char == "!" or char == "?" then
            local stop = index
            while stop <= length and text:sub(stop, stop):match("[%.%!%?]") do stop = stop + 1 end
            local term = text:sub(index, stop - 1)
            local after = stop
            while after <= length and text:sub(after, after):match("[\"'%)%]}%%]") do after = after + 1 end
            local whitespace = after > length or text:sub(after, after):match("%s") ~= nil
            local boundary = whitespace
            if boundary then
                if term:match("^%.%.%.$") then
                    local next_char = text:sub(after):match("%S")
                    if next_char ~= nil and next_char:match("%l") then boundary = false end
                elseif term == "." then
                    local before = table.concat(buffer)
                    local token = before:match("([%a%d%.]+)$") or ""
                    local lower = token:lower():gsub("%.$", "")
                    if abbreviations[lower]
                        or (#lower == 1 and lower:match("^%a$"))
                        or lower:find(".", 1, true) ~= nil then
                        boundary = false
                    end
                end
            end
            if boundary then
                buffer[#buffer + 1] = text:sub(index, after - 1)
                flush()
                index = after
                while index <= length and text:sub(index, index):match("%s") do index = index + 1 end
            else
                buffer[#buffer + 1] = text:sub(index, stop - 1)
                index = stop
                while index < after do
                    buffer[#buffer + 1] = text:sub(index, index)
                    index = index + 1
                end
            end
        else
            buffer[#buffer + 1] = char
            index = index + 1
        end
    end
    flush()
    return sentences
end

return sentence_split
