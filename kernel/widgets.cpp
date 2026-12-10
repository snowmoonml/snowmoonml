#include "widgets.hpp"
#include "interpreter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

extern "C"
{
    #include <lua.h>
    #include <lauxlib.h>
}

namespace
{
    using nlohmann::json;
    constexpr char slider_target[] = "snowmoon.slider";

    double snap(double value, double min, double max, double step)
    {
        const double bounded = std::clamp(value, min, max);
        const double last = std::floor(std::nextafter((max - min) / step, INFINITY));
        const double count = std::min(std::round((bounded - min) / step), last);
        return std::clamp(min + count * step, min, max);
    }
}

namespace snowmoon
{
    class slider_widget
    {
    public:
        explicit slider_widget(const xeus::xtarget* target) : comm(target)
        {
            comm.on_message([this](xeus::xmessage message)
            {
                const auto& content = message.content();
                const auto data = content.find("data");
                if (data != content.end() && data->is_object() && data->contains("value") &&
                    (*data)["value"].is_number())
                {
                    const auto proposed = (*data)["value"].get<double>();
                    if (std::isfinite(proposed)) value = snap(proposed, min, max, step);
                }
                send_value();
            });
            comm.on_close([this](xeus::xmessage) { opened = false; closed = true; });
        }

        void define(const std::string& label, double low, double high, double increment,
                    double initial, bool publish)
        {
            min = low;
            max = high;
            step = increment;
            value = snap(initialized ? value : initial, min, max, step);
            initialized = true;
            if (publish)
            {
                comm.open(json::object(), {{"label", label}, {"min", min}, {"max", max},
                                          {"step", step}, {"value", value}}, {});
                opened = true;
            }
        }

        void update(double proposed, bool publish)
        {
            if (!std::isfinite(proposed)) throw std::invalid_argument("Slider value must be finite");
            value = snap(proposed, min, max, step);
            if (publish && opened) send_value();
        }

        bool closed = false;
        double value = 0;

    private:
        void send_value() { comm.send(json::object(), {{"value", value}}, {}); }
        xeus::xcomm comm;
        double min = 0;
        double max = 1;
        double step = 1;
        bool opened = false;
        bool initialized = false;
    };

    widget_registry::widget_registry(xeus::xcomm_manager& comms)
    {
        comms.register_comm_target(slider_target, [](xeus::xcomm&& comm, xeus::xmessage)
        {
            comm.close(json::object(), json::object(), {});
        });
        target = comms.target(slider_target);
    }

    widget_registry::~widget_registry() = default;

    void widget_registry::define_slider(const std::string& label, double min, double max,
                                       double step, double initial, bool publish)
    {
        if (label.empty() || label.size() > 120 || !std::isfinite(min) || !std::isfinite(max) ||
            !std::isfinite(step) || !std::isfinite(initial) || min >= max || step <= 0 ||
            !std::isfinite(max - min) || step > max - min || (max - min) / step > 1e7)
            throw std::invalid_argument("Expected a label and a finite slider range, step and value");

        auto found = sliders.find(label);
        if (found == sliders.end())
        {
            if (sliders.size() >= 64) throw std::runtime_error("Slider limit reached");
            found = sliders.emplace(label, std::make_unique<slider_widget>(target)).first;
        }
        else if (found->second->closed)
        {
            found->second = std::make_unique<slider_widget>(target);
        }
        found->second->define(label, min, max, step, initial, publish);
    }

    double widget_registry::get_slider(const std::string& label) const
    {
        return sliders.at(label)->value;
    }

    void widget_registry::set_slider(const std::string& label, double value, bool publish)
    {
        sliders.at(label)->update(value, publish);
    }

    void interpreter::install_widgets()
    {
        auto* state = lua.get();
        lua_getglobal(state, "snowmoon");
        lua_pushlightuserdata(state, this);
        lua_pushcclosure(state, create_slider, 1);
        lua_setfield(state, -2, "slider");
        lua_pop(state, 1);
    }

    int interpreter::create_slider(lua_State* state)
    {
        auto& engine = *static_cast<interpreter*>(lua_touserdata(state, lua_upvalueindex(1)));
        if (!engine.widgets) return luaL_error(state, "Widgets are unavailable");
        size_t size = 0;
        const char* label = luaL_checklstring(state, 1, &size);
        const double min = luaL_checknumber(state, 2);
        const double max = luaL_checknumber(state, 3);
        const double step = luaL_checknumber(state, 4);
        const double initial = luaL_checknumber(state, 5);
        bool created = false;
        try
        {
            engine.widgets->define_slider(std::string(label, size), min, max, step, initial, !engine.silent);
            created = true;
        }
        catch (...) {}
        if (!created)
            return luaL_error(state, "Could not create slider: check its label, range, step, and session limit");
        lua_newtable(state);
        for (const auto& method : {std::pair{"get", &get_slider}, std::pair{"set", &set_slider}})
        {
            lua_pushlightuserdata(state, &engine);
            lua_pushlstring(state, label, size);
            lua_pushcclosure(state, method.second, 2);
            lua_setfield(state, -2, method.first);
        }
        return 1;
    }

    int interpreter::get_slider(lua_State* state)
    {
        auto& engine = *static_cast<interpreter*>(lua_touserdata(state, lua_upvalueindex(1)));
        if (!engine.widgets) return luaL_error(state, "Widgets are unavailable");
        size_t size = 0;
        const char* label = lua_tolstring(state, lua_upvalueindex(2), &size);
        try
        {
            lua_pushnumber(state, engine.widgets->get_slider(std::string(label, size)));
            return 1;
        }
        catch (...) {}
        return luaL_error(state, "Slider is unavailable");
    }

    int interpreter::set_slider(lua_State* state)
    {
        auto& engine = *static_cast<interpreter*>(lua_touserdata(state, lua_upvalueindex(1)));
        if (!engine.widgets) return luaL_error(state, "Widgets are unavailable");
        const double value = luaL_checknumber(state, 2);
        size_t size = 0;
        const char* label = lua_tolstring(state, lua_upvalueindex(2), &size);
        try
        {
            engine.widgets->set_slider(std::string(label, size), value, !engine.silent);
            return 0;
        }
        catch (...) {}
        return luaL_error(state, "Could not set slider value");
    }
}
