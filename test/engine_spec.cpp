#include "interpreter.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

using nlohmann::json;

namespace
{
    void check(bool condition, const char* message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    std::string fixture(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot read " + path.string());
        return std::string(std::istreambuf_iterator<char>(file), {});
    }

    struct session
    {
        std::vector<std::pair<std::string, json>> events;
        snowmoon::interpreter engine;

        session()
        {
            engine.register_publisher([this](auto, const std::string& kind, auto, json content, auto)
            {
                events.emplace_back(kind, std::move(content));
            });
            engine.configure();
        }

        json run(const std::string& code, bool silent = false)
        {
            events.clear();
            json reply;
            engine.execute_request({}, [&](json result) { reply = std::move(result); },
                                   code, {silent, false, false}, json::object());
            return reply;
        }

        std::string stream(const std::string& name) const
        {
            std::string result;
            for (const auto& [kind, content] : events)
            {
                if (kind == "stream" && content["name"] == name)
                    result += content["text"].get<std::string>();
            }
            return result;
        }
    };
}

int main(int argc, char** argv)
{
    try
    {
        check(argc == 2, "Expected a fixture directory");
        const std::filesystem::path cells = argv[1];
        session notebook;
        check(notebook.run(fixture(cells / "setup.lua"))["status"] == "ok", "Setup failed");
        check(notebook.run(fixture(cells / "streams.lua"))["status"] == "ok", "Second cell failed");
        check(notebook.stream("stdout") == "value\t42\nwritten\n", "Wrong stdout");
        check(notebook.stream("stderr") == "diagnostic\n", "Wrong stderr");

        check(notebook.run("print('quiet'); io.stderr:write('quiet')", true)["status"] == "ok",
              "Silent cell failed");
        check(notebook.events.empty(), "Silent execution emitted output");
        const auto syntax = notebook.run("local =");
        check(syntax["ename"] == "SyntaxError", "Wrong syntax error");
        const auto runtime = notebook.run("error('fixture error')");
        check(runtime["ename"] == "LuaError", "Wrong runtime error");
        check(runtime["evalue"].get<std::string>().find("fixture error") != std::string::npos,
              "Runtime error lost its message");
        check(std::count_if(notebook.events.begin(), notebook.events.end(), [](const auto& event)
        {
            return event.first == "error" && event.second.value("ename", "") == "LuaError";
        }) == 1,
              "Runtime error did not publish an error event");
        check(notebook.run("assert(value == 42)")["status"] == "ok", "Session did not recover");
        session fresh;
        check(fresh.run("assert(value == nil)")["status"] == "ok", "Unexpected shared state");
        std::cout << "PASS LuaJIT, FFI, cell state, streams, errors, and session isolation\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
