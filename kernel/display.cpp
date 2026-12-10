#include "interpreter.hpp"
#include "line_plot.h"

#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include <openssl/evp.h>

extern "C"
{
    #include <lua.h>
    #include <lauxlib.h>
}

namespace snowmoon
{
    void interpreter::install_display()
    {
        auto* state = lua.get();
        lua_newtable(state);
        lua_pushlightuserdata(state, this);
        lua_pushcclosure(state, display, 1);
        lua_setfield(state, -2, "display");
        lua_pushlightuserdata(state, this);
        lua_pushcclosure(state, plot, 1);
        lua_setfield(state, -2, "plot");
        lua_setglobal(state, "snowmoon");
    }

    int interpreter::display(lua_State* state)
    {
        auto& engine = *static_cast<interpreter*>(lua_touserdata(state, lua_upvalueindex(1)));
        luaL_checktype(state, 1, LUA_TSTRING);
        luaL_checktype(state, 2, LUA_TSTRING);
        size_t mime_size, payload_size;
        const char* mime = lua_tolstring(state, 1, &mime_size);
        const char* payload = lua_tolstring(state, 2, &payload_size);
        const std::string_view kind(mime, mime_size);
        if (kind != "application/json" && kind != "image/png" && kind != "image/jpeg")
            return luaL_argerror(state, 1, "expected application/json, image/png, or image/jpeg");

        try
        {
            auto value = kind == "application/json"
                ? nlohmann::json::parse(payload, payload + payload_size, nullptr, false)
                : nlohmann::json(std::string_view(payload, payload_size));
            if (!value.is_discarded())
            {
                if (!engine.silent)
                {
                    using nlohmann::json;
                    engine.display_data({{std::string(kind), std::move(value)}},
                                        json::object(), json::object());
                }
                return 0;
            }
        }
        catch (...) {}
        return luaL_error(state, "could not publish display data; application/json requires valid JSON");
    }

    int interpreter::plot(lua_State* state)
    {
        auto& engine = *static_cast<interpreter*>(lua_touserdata(state, lua_upvalueindex(1)));
        luaL_checktype(state, 1, LUA_TTABLE);
        if (!lua_isnoneornil(state, 2)) luaL_checktype(state, 2, LUA_TSTRING);
        size_t title_size;
        const char* title = luaL_optlstring(state, 2, "Line plot", &title_size);
        if (title_size > 200) return luaL_argerror(state, 2, "title must be at most 200 bytes");

        const auto size = lua_objlen(state, 1);
        if (size < 2 || size > 10000)
            return luaL_argerror(state, 1, "expected between 2 and 10000 values");
        lua_pushnil(state);
        while (lua_next(state, 1) != 0)
        {
            const auto index = lua_tonumber(state, -2);
            if (lua_type(state, -2) != LUA_TNUMBER || index < 1 || index > size || std::floor(index) != index)
                return luaL_argerror(state, 1, "expected a dense array of finite numbers");
            lua_pop(state, 1);
        }
        for (size_t i = 1; i <= size; ++i)
        {
            lua_rawgeti(state, 1, static_cast<int>(i));
            const bool valid = lua_type(state, -1) == LUA_TNUMBER && std::isfinite(lua_tonumber(state, -1));
            lua_pop(state, 1);
            if (!valid) return luaL_argerror(state, 1, "expected a dense array of finite numbers");
        }
        if (engine.silent) return 0;

        try
        {
            using nlohmann::json;
            std::vector<double> values;
            values.reserve(size);
            for (size_t i = 1; i <= size; ++i)
            {
                lua_rawgeti(state, 1, static_cast<int>(i));
                values.push_back(lua_tonumber(state, -1));
                lua_pop(state, 1);
            }
            int png_size = 0;
            const std::unique_ptr<unsigned char, decltype(&snowmoon_free_plot)> png(
                snowmoon_line_plot(values.data(), values.size(), &png_size), snowmoon_free_plot);
            if (!png || png_size <= 0) throw std::runtime_error("PNG rendering failed");
            std::string encoded(4 * ((static_cast<size_t>(png_size) + 2) / 3) + 1, '\0');
            const int encoded_size = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(encoded.data()),
                                                     png.get(), png_size);
            if (encoded_size <= 0) throw std::runtime_error("PNG encoding failed");
            encoded.resize(encoded_size);
            const std::string label = title_size ? std::string(title, title_size) : "Line plot";
            engine.display_data({
                {"image/png", std::move(encoded)},
                {"application/vnd.snowmoon.lineplot+json", {{"title", label}, {"values", std::move(values)}}},
                {"text/plain", label + " (" + std::to_string(size) + " points)"},
            }, json::object(), json::object());
            return 0;
        }
        catch (...) {}
        return luaL_error(state, "could not render or publish line plot");
    }
}
