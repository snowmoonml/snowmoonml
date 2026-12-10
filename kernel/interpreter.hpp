// Adapted from xeus-lua include/xeus-lua/xinterpreter.hpp, BSD-3-Clause.
// Copyright (c) 2021, Thorsten Beier and QuantStack.

#pragma once

#include <memory>

#include "xeus/xinterpreter.hpp"

struct lua_State;

namespace snowmoon
{
    class widget_registry;

    class interpreter final : public xeus::xinterpreter
    {
    public:
        interpreter();
        ~interpreter() override;
        void release_widgets();

    private:
        void configure_impl() override;
        void execute_request_impl(send_reply_callback reply, int execution_count,
                                  const std::string& code, xeus::execute_request_config config,
                                  nlohmann::json user_expressions) override;
        nlohmann::json complete_request_impl(const std::string&, int cursor) override;
        nlohmann::json inspect_request_impl(const std::string&, int, int) override;
        nlohmann::json is_complete_request_impl(const std::string& code) override;
        nlohmann::json kernel_info_request_impl() override;
        nlohmann::json shutdown_request_impl(bool restart) override;
        nlohmann::json interrupt_request_impl() override;

        static int stream(lua_State* state);
        static int display(lua_State* state);
        static int plot(lua_State* state);
        static int create_slider(lua_State* state);
        static int get_slider(lua_State* state);
        static int set_slider(lua_State* state);
        void install_display();
        void install_results();
        void publish_result(int index, int execution_count);
        void install_widgets();
        int preview_function = 0;
        bool silent = true;
        std::unique_ptr<widget_registry> widgets;
        std::unique_ptr<lua_State, void (*)(lua_State*)> lua;
    };
}
