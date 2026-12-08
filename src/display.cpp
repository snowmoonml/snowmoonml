#include "interpreter.hpp"

#include <string_view>
#include <utility>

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
}
