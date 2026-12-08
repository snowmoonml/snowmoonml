#pragma once

#include <map>
#include <memory>
#include <string>

#include "xeus/xcomm.hpp"

namespace snowmoon
{
    class slider_widget;

    class widget_registry
    {
    public:
        explicit widget_registry(xeus::xcomm_manager& comms);
        ~widget_registry();
        void define_slider(const std::string& label, double min, double max,
                           double step, double initial, bool publish);
        double get_slider(const std::string& label) const;
        void set_slider(const std::string& label, double value, bool publish);

    private:
        const xeus::xtarget* target;
        std::map<std::string, std::unique_ptr<slider_widget>> sliders;
    };
}
