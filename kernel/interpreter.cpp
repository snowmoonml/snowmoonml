// Adapted from xeus-lua src/xinterpreter.cpp and src/xio.cpp, BSD-3-Clause.
// Copyright (c) 2021, Thorsten Beier and QuantStack.

#include "interpreter.hpp"
#include "widgets.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "xeus/xhelper.hpp"

extern "C"
{
    #include <lua.h>
    #include <lauxlib.h>
    #include <lualib.h>
    #include <luajit.h>
}

namespace
{
    constexpr char stream_setup[] = R"lua(
        local send = ...
        local tostring, concat, select = tostring, table.concat, select
        local function arguments(convert, ...)
            local parts = {}
            for i = 1, select("#", ...) do
                parts[i] = convert((select(i, ...)))
            end
            return parts
        end
        print = function(...)
            send("stdout", concat(arguments(tostring, ...), "\t") .. "\n")
        end
        local function output(name)
            local stream = {}
            function stream:write(...)
                local parts = arguments(function(value)
                    local kind = type(value)
                    if kind ~= "string" and kind ~= "number" then
                        error("expected a string or number", 3)
                    end
                    return tostring(value)
                end, ...)
                send(name, concat(parts))
                return self
            end
            function stream:flush() return true end
            return stream
        end
        local stdout, stderr = output("stdout"), output("stderr")
        local write, flush, current_output = io.write, io.flush, io.output
        local default_file = current_output()
        io.stdout, io.stderr = stdout, stderr
        io.write = function(...)
            if current_output() == default_file then return stdout:write(...) end
            return write(...)
        end
        io.flush = function()
            if current_output() == default_file then return stdout:flush() end
            return flush()
        end
    )lua";

    std::string error_text(lua_State* state)
    {
        size_t size = 0;
        if (const char* text = lua_tolstring(state, -1, &size))
        {
            return std::string(text, size);
        }
        return std::string("Lua raised a ") + luaL_typename(state, -1) + " value";
    }

    struct cell_load
    {
        int status;
        bool incomplete_expression = false;
    };

    cell_load load_cell(lua_State* state, const std::string& code, const char* name)
    {
        const std::string expression = "return " + code;
        const int status = luaL_loadbuffer(state, expression.data(), expression.size(), name);
        if (status != LUA_ERRSYNTAX) return {status};
        const bool incomplete = error_text(state).find("<eof>") != std::string::npos;
        lua_pop(state, 1);
        return {luaL_loadbuffer(state, code.data(), code.size(), name), incomplete};
    }
}

namespace snowmoon
{
    interpreter::interpreter() : lua(luaL_newstate(), lua_close)
    {
        if (!lua) throw std::runtime_error("Could not allocate LuaJIT state");
        lua_State* state = lua.get();
        luaL_openlibs(state);
        if (luaL_loadbuffer(state, stream_setup, sizeof(stream_setup) - 1, "=streams") != 0)
        {
            throw std::runtime_error(error_text(state));
        }
        lua_pushlightuserdata(state, this);
        lua_pushcclosure(state, stream, 1);
        if (lua_pcall(state, 1, 0, 0) != 0)
        {
            throw std::runtime_error(error_text(state));
        }
        install_display();
        install_widgets();
        install_results();
    }

    interpreter::~interpreter() = default;

    void interpreter::release_widgets()
    {
        widgets.reset();
    }

    int interpreter::stream(lua_State* state)
    {
        auto& engine = *static_cast<interpreter*>(lua_touserdata(state, lua_upvalueindex(1)));
        const char* name = luaL_checkstring(state, 1);
        size_t size = 0;
        const char* text = luaL_checklstring(state, 2, &size);
        if (!engine.silent)
        {
            try
            {
                engine.publish_stream(name, std::string(text, size));
                return 0;
            }
            catch (...) {}
            return luaL_error(state, "could not publish Lua output");
        }
        return 0;
    }

    void interpreter::configure_impl()
    {
        widgets = std::make_unique<widget_registry>(comm_manager());
    }

    void interpreter::execute_request_impl(send_reply_callback reply, int execution_count,
                                           const std::string& code, xeus::execute_request_config config,
                                           nlohmann::json)
    {
        auto* state = lua.get();
        const auto name = "=cell " + std::to_string(execution_count);
        const int base = lua_gettop(state);
        silent = config.silent;
        const auto loaded = load_cell(state, code, name.c_str());
        const int result = loaded.status == 0 ? lua_pcall(state, 0, LUA_MULTRET, 0) : loaded.status;
        std::string message;
        bool succeeded = result == 0;
        if (!succeeded) message = error_text(state);
        else if (!silent)
        {
            try
            {
                const int top = lua_gettop(state);
                for (int index = base + 1; index <= top; ++index) publish_result(index, execution_count);
            }
            catch (const std::exception& error)
            {
                succeeded = false;
                message = error.what();
            }
        }
        lua_settop(state, base);
        silent = true;
        if (succeeded)
        {
            reply(xeus::create_successful_reply());
            return;
        }

        const char* type = loaded.status == LUA_ERRSYNTAX ? "SyntaxError" : "LuaError";
        const std::vector<std::string> traceback{message};
        if (!config.silent) publish_execution_error(type, message, traceback);
        reply(xeus::create_error_reply(type, message, traceback));
    }

    nlohmann::json interpreter::complete_request_impl(const std::string&, int cursor)
    {
        return xeus::create_complete_reply(nlohmann::json::array(), cursor, cursor);
    }

    nlohmann::json interpreter::inspect_request_impl(const std::string&, int, int)
    {
        return xeus::create_inspect_reply();
    }

    nlohmann::json interpreter::is_complete_request_impl(const std::string& code)
    {
        auto* state = lua.get();
        const auto loaded = load_cell(state, code, "=cell");
        const bool incomplete = loaded.status == LUA_ERRSYNTAX &&
            (loaded.incomplete_expression || error_text(state).find("<eof>") != std::string::npos);
        lua_pop(state, 1);
        return xeus::create_is_complete_reply(loaded.status == 0 ? "complete" : incomplete ? "incomplete" : "invalid");
    }

    nlohmann::json interpreter::kernel_info_request_impl()
    {
        auto info = xeus::create_info_reply("snowmoon", "0.1.0", "lua", LUAJIT_VERSION,
                                            "text/x-lua", ".lua");
        info["banner"] = "Snowmoon (" LUAJIT_VERSION ")";
        return info;
    }

    nlohmann::json interpreter::shutdown_request_impl(bool restart)
    {
        return xeus::create_shutdown_reply(restart);
    }

    nlohmann::json interpreter::interrupt_request_impl()
    {
        return {{"status", "error"}, {"ename", "NotImplemented"},
                {"evalue", "Interrupts are not supported by this engine"}, {"traceback", nlohmann::json::array()}};
    }
}
