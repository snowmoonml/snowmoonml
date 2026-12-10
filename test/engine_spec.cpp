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
        xeus::xcomm_manager comms;
        snowmoon::interpreter engine;

        session()
        {
            engine.register_publisher([this](auto, const std::string& kind, auto, json content, auto)
            {
                events.emplace_back(kind, std::move(content));
            });
            engine.register_comm_manager(&comms);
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

        json result() const
        {
            const auto event = std::find_if(events.begin(), events.end(), [](const auto& entry)
            {
                return entry.first == "execute_result";
            });
            check(event != events.end(), "Expected an execute_result");
            return event->second.at("data");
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

        check(notebook.run("gain = snowmoon.slider('Gain', 0, 10, 1, 3); assert(gain:get() == 3)")["status"] == "ok",
              "Slider setup failed");
        check(notebook.comms.comms().size() == 1, "Expected one registered slider comm");
        const auto slider_id = std::string(notebook.comms.comms().begin()->first);
        notebook.comms.comm_msg(xeus::xmessage({}, json::object(), json::object(), json::object(),
                                              {{"comm_id", slider_id}, {"data", {{"value", 7}}}}, {}));
        check(notebook.run("assert(gain:get() == 7); gain:set(12); assert(gain:get() == 10)")["status"] == "ok",
              "Slider did not apply, clamp, and retain its value");
        check(notebook.run("assert(snowmoon.slider('Gain', 0, 10, 1, 3):get() == 10)")["status"] == "ok",
              "Rerunning the slider cell reset its value");
        check(notebook.run("snowmoon.slider('Bad', 10, 0, 1, 3)")["status"] == "error",
              "Invalid slider range did not fail");

        const auto display = fixture(cells / "display.lua");
        check(notebook.run(display)["status"] == "ok", "Display cell failed");
        std::vector<json> bundles;
        for (const auto& [kind, content] : notebook.events)
        {
            if (kind == "display_data") bundles.push_back(content.at("data"));
        }
        check(bundles.size() == 5, "Expected five display outputs");
        check(bundles[0].at("application/json").at("values") == json::array({3, 2, 1}),
              "Plot data must arrive as structured JSON");
        check(bundles[1].at("image/png").get<std::string>().find("iVBOR") == 0,
              "PNG payload did not arrive as base64");
        check(bundles[2].at("application/vnd.snowmoon.lineplot+json") ==
                  json({{"title", "Training loss"}, {"values", json::array({3, 2.5, 1})}}),
              "Line plot payload did not arrive as structured JSON");
        check(bundles[2].at("text/plain") == "Training loss (3 points)", "Missing plot text fallback");
        for (size_t i = 2; i < bundles.size(); ++i)
            check(bundles[i].at("image/png").get<std::string>().rfind("iVBORw0KGgo", 0) == 0,
                  "Native line plot did not arrive as a PNG");
        check(notebook.run(display, true)["status"] == "ok" && notebook.events.empty(),
              "Silent cell emitted display data");
        check(notebook.run("snowmoon.display('application/json', '{')")["status"] == "error",
              "Invalid JSON was accepted");
        check(notebook.run("snowmoon.display('text/html', '<p>hi</p>')")["status"] == "error",
              "Unsupported MIME type was accepted");
        std::cout << "PASS structured JSON, PNG payloads, silent display, and display errors\n";

        check(notebook.run(fixture(cells / "tensor.lua"))["status"] == "ok", "Tensor setup failed");
        check(notebook.run("value * 10")["status"] == "ok", "Expression cell failed");
        check(notebook.result().at("text/plain") == "50", "Expression lost the previous cell's value");
        check(notebook.engine.is_complete_request("value * 10")["status"] == "complete", "Expression was incomplete");
        check(notebook.engine.is_complete_request("value *")["status"] == "incomplete", "Partial expression was complete");
        check(notebook.run("return matrix:transpose(1, 2)")["status"] == "ok", "Tensor result failed");
        const auto preview = notebook.result();
        check(preview.at("application/vnd.snowmoon.tensor+json").at("rows") ==
              json::array({json::array({"1", "4"}), json::array({"2", "5"}), json::array({"3", "6"})}),
              "Tensor preview used the wrong strides");
        check(preview.at("text/html").get<std::string>().find("<tr><td>3</td><td>6</td></tr>") != std::string::npos,
              "Tensor result was missing HTML");
        check(preview.at("text/plain").get<std::string>().find("3\t6") != std::string::npos,
              "Tensor result was missing a text fallback");
        check(notebook.run("return matrix:cast('bfloat16'):transpose(1, 2)")["status"] == "ok",
              "BFloat16 tensor result failed");
        const auto bfloat_preview = notebook.result().at("application/vnd.snowmoon.tensor+json");
        check(bfloat_preview.at("rows") == preview.at("application/vnd.snowmoon.tensor+json").at("rows") &&
              bfloat_preview.at("label").get<std::string>().find("bfloat16") != std::string::npos,
              "BFloat16 preview used encoded values");
        check(notebook.run("sm.tensor({3}, {}):expand({10, 10})")["status"] == "ok", "Expanded tensor failed");
        check(notebook.result().at("application/vnd.snowmoon.tensor+json").at("omitted") == 52,
              "Tensor preview exceeded its size limit");
        check(notebook.run("sm.tensor({}, {0, 3})")["status"] == "ok", "Empty tensor failed");
        check(notebook.result().at("text/plain").get<std::string>().find("Empty tensor") != std::string::npos,
              "Empty tensor had no description");
        check(notebook.run("matrix", true)["status"] == "ok" && notebook.events.empty(), "Silent result leaked");
        std::cout << "PASS ML imports, persistent expression cells, and bounded tensor MIME output\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
