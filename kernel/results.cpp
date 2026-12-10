#include "interpreter.hpp"
#include "lua_assets.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

extern "C"
{
    #include <lua.h>
    #include <lauxlib.h>
}

namespace
{
    using nlohmann::json;

    std::string string_at(lua_State* state, int index)
    {
        size_t length = 0;
        const char* value = lua_tolstring(state, index, &length);
        if (!value) throw std::runtime_error("Expected text in the cell result");
        return std::string(value, length);
    }

    std::string escape_html(std::string_view value)
    {
        std::string escaped;
        for (char character : value)
        {
            switch (character)
            {
            case '&': escaped += "&amp;"; break;
            case '<': escaped += "&lt;"; break;
            case '>': escaped += "&gt;"; break;
            default: escaped += character; break;
            }
        }
        return escaped;
    }

    json tensor_bundle(lua_State* state)
    {
        lua_getfield(state, -1, "label");
        const auto label = string_at(state, -1);
        lua_pop(state, 1);
        lua_getfield(state, -1, "omitted");
        const auto omitted = lua_tonumber(state, -1);
        lua_pop(state, 1);
        lua_getfield(state, -1, "rows");

        std::string plain = label;
        std::string html = "<table><caption>" + escape_html(label) + "</caption><tbody>";
        json rows = json::array();
        for (size_t row = 1; row <= lua_objlen(state, -1); ++row)
        {
            lua_rawgeti(state, -1, static_cast<int>(row));
            json values = json::array();
            plain += '\n';
            html += "<tr>";
            for (size_t column = 1; column <= lua_objlen(state, -1); ++column)
            {
                lua_rawgeti(state, -1, static_cast<int>(column));
                auto value = string_at(state, -1);
                lua_pop(state, 1);
                if (column != 1) plain += '\t';
                plain += value;
                html += "<td>" + escape_html(value) + "</td>";
                values.push_back(std::move(value));
            }
            lua_pop(state, 1);
            html += "</tr>";
            rows.push_back(std::move(values));
        }
        lua_pop(state, 1);
        html += "</tbody></table>";
        if (omitted > 0)
        {
            const auto notice = std::to_string(static_cast<unsigned long long>(omitted)) + " values omitted";
            plain += '\n' + notice;
            html += "<p>" + notice + "</p>";
        }
        else if (rows.empty())
        {
            plain += "\nEmpty tensor";
            html += "<p>Empty tensor</p>";
        }
        return {{"text/plain", std::move(plain)}, {"text/html", std::move(html)},
                {"application/vnd.snowmoon.tensor+json", {{"label", label}, {"rows", std::move(rows)},
                                                           {"omitted", omitted}}}};
    }
}

namespace snowmoon
{
    void interpreter::install_results()
    {
        auto* state = lua.get();
        if (luaL_loadbuffer(state, tensor_preview_source, sizeof(tensor_preview_source) - 1, "=tensor preview") != 0)
            throw std::runtime_error(string_at(state, -1));
        lua_pushstring(state, lua_package_root);
        if (lua_pcall(state, 1, 1, 0) != 0) throw std::runtime_error(string_at(state, -1));
        preview_function = luaL_ref(state, LUA_REGISTRYINDEX);
    }

    void interpreter::publish_result(int index, int execution_count)
    {
        auto* state = lua.get();
        json bundle;
        switch (lua_type(state, index))
        {
        case LUA_TNUMBER:
            bundle = {{"text/plain", string_at(state, index)}};
            break;
        case LUA_TSTRING:
            // The Jupyter reply is UTF-8 even when a Lua string contains arbitrary bytes.
            bundle = {{"text/plain", json::parse(json(string_at(state, index)).dump(
                -1, ' ', false, json::error_handler_t::replace))}};
            break;
        case LUA_TBOOLEAN:
            bundle = {{"text/plain", lua_toboolean(state, index) ? "true" : "false"}};
            break;
        case LUA_TTABLE:
            lua_rawgeti(state, LUA_REGISTRYINDEX, preview_function);
            lua_pushvalue(state, index);
            if (lua_pcall(state, 1, 1, 0) != 0) throw std::runtime_error(string_at(state, -1));
            if (lua_istable(state, -1)) bundle = tensor_bundle(state);
            lua_pop(state, 1);
            break;
        default:
            break;
        }
        if (!bundle.is_null()) publish_execution_result(execution_count, std::move(bundle), json::object());
    }
}
