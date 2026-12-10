// Adapted from xeus-lua src/main.cpp, BSD-3-Clause.
// Copyright (c) 2021, Thorsten Beier and QuantStack.

#include "interpreter.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <string_view>

#include "xeus/xkernel.hpp"
#include "xeus/xkernel_configuration.hpp"
#include "xeus-zmq/xserver_zmq_split.hpp"
#include "xeus-zmq/xzmq_context.hpp"

int main(int argc, char** argv)
{
    if (argc != 3 || std::string_view(argv[1]) != "-f")
    {
        std::cerr << "Usage: snowmoon-kernel -f <connection.json>\n";
        return 2;
    }

    try
    {
        auto interpreter = std::make_unique<snowmoon::interpreter>();
        auto* engine = interpreter.get();
        xeus::xkernel kernel(
            xeus::load_configuration(argv[2]), xeus::get_user_name(),
            xeus::make_zmq_context(), std::move(interpreter),
            xeus::make_xserver_shell_main, xeus::make_in_memory_history_manager(),
            nullptr, xeus::make_null_debugger, nlohmann::json::object());
        try
        {
            kernel.start();
        }
        catch (...)
        {
            engine->release_widgets();
            throw;
        }
        // Release comm objects while the kernel's comm manager is still alive.
        engine->release_widgets();
    }
    catch (const std::exception& error)
    {
        std::cerr << "snowmoon-kernel: " << error.what() << '\n';
        return 1;
    }
}
