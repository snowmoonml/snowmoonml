-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Porter stemmer matching NLTK PorterStemmer (NLTK_EXTENSIONS), NLTK 3.10.4.
-- The tokenizer only feeds lowercase [a-z0-9] tokens, so string suffixes are exact.

local porter = {}

local vowels = { a = true, e = true, i = true, o = true, u = true }
local irregular = {
    sky = "sky", skies = "sky", dying = "die", lying = "lie", tying = "tie",
    news = "news", innings = "inning", inning = "inning", outings = "outing",
    outing = "outing", cannings = "canning", canning = "canning", howe = "howe",
    proceed = "proceed", exceed = "exceed", succeed = "succeed",
}

local function consonant_flags(word)
    local flags = {}
    for index = 1, #word do
        local character = word:sub(index, index)
        if vowels[character] then
            flags[index] = false
        elseif character == "y" then
            flags[index] = index == 1 and true or not flags[index - 1]
        else
            flags[index] = true
        end
    end
    return flags
end

local function measure(stem)
    local flags = consonant_flags(stem)
    local count, previous_vowel = 0, false
    for index = 1, #stem do
        if not flags[index] then
            previous_vowel = true
        elseif previous_vowel then
            count, previous_vowel = count + 1, false
        end
    end
    return count
end

local function has_positive_measure(stem) return measure(stem) > 0 end

local function contains_vowel(stem)
    local flags = consonant_flags(stem)
    for index = 1, #stem do if not flags[index] then return true end end
    return false
end

local function ends_double_consonant(word)
    local length = #word
    if length < 2 or word:sub(-1) ~= word:sub(-2, -2) then return false end
    local flags = consonant_flags(word)
    return flags[length]
end

local function ends_cvc(word)
    local length = #word
    local flags = consonant_flags(word)
    if length >= 3 and flags[length - 2] and not flags[length - 1] and flags[length]
        and word:sub(-1) ~= "w" and word:sub(-1) ~= "x" and word:sub(-1) ~= "y" then
        return true
    end
    return length == 2 and not flags[1] and flags[2]
end

local function replace_suffix(word, suffix, replacement)
    if suffix == "" then return word .. replacement end
    return word:sub(1, #word - #suffix) .. replacement
end

local function apply_rules(word, rules)
    for _, rule in ipairs(rules) do
        local suffix, replacement, condition = rule[1], rule[2], rule[3]
        if suffix == "*d" then
            if ends_double_consonant(word) then
                local stem = word:sub(1, #word - 2)
                if condition == nil or condition(stem) then return stem .. replacement end
                return word
            end
        elseif suffix == "" or word:sub(-#suffix) == suffix then
            local stem = suffix == "" and word or word:sub(1, #word - #suffix)
            if condition == nil or condition(stem) then return stem .. replacement end
            return word
        end
    end
    return word
end

local function step1a(word)
    if word:sub(-3) == "ies" and #word == 4 then return replace_suffix(word, "ies", "ie") end
    return apply_rules(word, {
        { "sses", "ss" }, { "ies", "i" }, { "ss", "ss" }, { "s", "" },
    })
end

local function step1b(word)
    if word:sub(-3) == "ied" then
        if #word == 4 then return replace_suffix(word, "ied", "ie") end
        return replace_suffix(word, "ied", "i")
    end
    if word:sub(-3) == "eed" then
        local stem = replace_suffix(word, "eed", "")
        if measure(stem) > 0 then return stem .. "ee" end
        return word
    end
    local succeeded, stem
    for _, suffix in ipairs({ "ed", "ing" }) do
        if word:sub(-#suffix) == suffix then
            local intermediate = word:sub(1, #word - #suffix)
            if contains_vowel(intermediate) then
                succeeded, stem = true, intermediate
                break
            end
        end
    end
    if not succeeded then return word end
    local last = stem:sub(-1)
    return apply_rules(stem, {
        { "at", "ate" },
        { "bl", "ble" },
        { "iz", "ize" },
        { "*d", last, function() return last ~= "l" and last ~= "s" and last ~= "z" end },
        { "", "e", function(value) return measure(value) == 1 and ends_cvc(value) end },
    })
end

local function step1c(word)
    if word:sub(-1) ~= "y" then return word end
    local stem = word:sub(1, #word - 1)
    local flags = consonant_flags(stem)
    if #stem > 1 and flags[#stem] then return stem .. "i" end
    return word
end

local function step2(word)
    if word:sub(-4) == "alli" and has_positive_measure(word:sub(1, #word - 4)) then
        return step2(replace_suffix(word, "alli", "al"))
    end
    local function positive(value) return has_positive_measure(value) end
    local original = word
    return apply_rules(word, {
        { "ational", "ate", positive },
        { "tional", "tion", positive },
        { "enci", "ence", positive },
        { "anci", "ance", positive },
        { "izer", "ize", positive },
        { "bli", "ble", positive },
        { "alli", "al", positive },
        { "entli", "ent", positive },
        { "eli", "e", positive },
        { "ousli", "ous", positive },
        { "ization", "ize", positive },
        { "ation", "ate", positive },
        { "ator", "ate", positive },
        { "alism", "al", positive },
        { "iveness", "ive", positive },
        { "fulness", "ful", positive },
        { "ousness", "ous", positive },
        { "aliti", "al", positive },
        { "iviti", "ive", positive },
        { "biliti", "ble", positive },
        { "fulli", "ful", positive },
        { "logi", "log", function() return has_positive_measure(original:sub(1, #original - 3)) end },
    })
end

local function step3(word)
    local function positive(value) return has_positive_measure(value) end
    return apply_rules(word, {
        { "icate", "ic", positive },
        { "ative", "", positive },
        { "alize", "al", positive },
        { "iciti", "ic", positive },
        { "ical", "ic", positive },
        { "ful", "", positive },
        { "ness", "", positive },
    })
end

local function step4(word)
    local function more_than_one(value) return measure(value) > 1 end
    return apply_rules(word, {
        { "al", "", more_than_one },
        { "ance", "", more_than_one },
        { "ence", "", more_than_one },
        { "er", "", more_than_one },
        { "ic", "", more_than_one },
        { "able", "", more_than_one },
        { "ible", "", more_than_one },
        { "ant", "", more_than_one },
        { "ement", "", more_than_one },
        { "ment", "", more_than_one },
        { "ent", "", more_than_one },
        { "ion", "", function(stem)
            local last = stem:sub(-1)
            return measure(stem) > 1 and (last == "s" or last == "t")
        end },
        { "ou", "", more_than_one },
        { "ism", "", more_than_one },
        { "ate", "", more_than_one },
        { "iti", "", more_than_one },
        { "ous", "", more_than_one },
        { "ive", "", more_than_one },
        { "ize", "", more_than_one },
    })
end

local function step5a(word)
    if word:sub(-1) == "e" then
        local stem = word:sub(1, #word - 1)
        local value = measure(stem)
        if value > 1 then return stem end
        if value == 1 and not ends_cvc(stem) then return stem end
    end
    return word
end

local function step5b(word)
    local original = word
    return apply_rules(word, {
        { "ll", "l", function() return measure(original:sub(1, #original - 1)) > 1 end },
    })
end

function porter.stem(word)
    assert(type(word) == "string", "porter stem expects a string")
    local stem = word:lower()
    if irregular[stem] then return irregular[stem] end
    if #word <= 2 then return stem end
    stem = step1a(stem)
    stem = step1b(stem)
    stem = step1c(stem)
    stem = step2(stem)
    stem = step3(stem)
    stem = step4(stem)
    stem = step5a(stem)
    stem = step5b(stem)
    return stem
end

return porter
