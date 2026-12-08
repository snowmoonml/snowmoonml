#include "kernel_session.hpp"
#include "jupyter_wire.hpp"

#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <openssl/rand.h>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "xeus/xmessage.hpp"
#include "xeus/xkernel_configuration.hpp"

extern char** environ;

namespace
{
    using nlohmann::json;
    using namespace std::chrono_literals;
    using clock_type = std::chrono::steady_clock;

    class kernel_process
    {
    public:
        kernel_process()
        {
            // xeus-zmq 4.x reads the bound endpoint into a 32-byte buffer.
            char name[] = "/tmp/sm.XXXXXX";
            const char* directory = mkdtemp(name);
            if (!directory) throw std::system_error(errno, std::generic_category(), "mkdtemp");
            path = directory;
        }

        ~kernel_process()
        {
            if (pid > 0)
            {
                // Reap the child, including a session stuck in native code.
                kill(pid, SIGKILL);
                while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            }
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }

        kernel_process(const kernel_process&) = delete;
        kernel_process& operator=(const kernel_process&) = delete;

        xeus::xkernel_configuration start(const std::filesystem::path& launcher)
        {
            xeus::xkernel_configuration config;
            config.m_transport = "ipc";
            config.m_ip = (path / "k").string();
            config.m_shell_port = "1";
            config.m_iopub_port = "2";
            config.m_stdin_port = "3";
            config.m_control_port = "4";
            config.m_hb_port = "5";
            unsigned char random[32];
            if (RAND_bytes(random, sizeof(random)) != 1)
                throw std::runtime_error("Could not generate kernel credentials");
            constexpr char hex[] = "0123456789abcdef";
            for (const auto byte : random)
            {
                config.m_key += hex[byte >> 4];
                config.m_key += hex[byte & 15];
            }

            auto file = (path / "connection.json").string();
            {
                std::ofstream out(file);
                out.exceptions(std::ios::badbit | std::ios::failbit);
                out << json{
                    {"transport", config.m_transport}, {"ip", config.m_ip}, {"key", config.m_key},
                    {"signature_scheme", config.m_signature_scheme},
                    {"shell_port", 1}, {"iopub_port", 2}, {"stdin_port", 3},
                    {"control_port", 4}, {"hb_port", 5},
                };
                out.close();
            }
            auto executable = launcher.string();
            char option[] = "-f";
            char* args[]{executable.data(), option, file.data(), nullptr};
            pid_t child = -1;
            const int error = posix_spawn(&child, executable.c_str(), nullptr, nullptr, args, environ);
            if (error) throw std::system_error(error, std::generic_category(), "starting kernel");
            pid = child;
            return config;
        }

        bool exited()
        {
            const auto result = waitpid(pid, nullptr, WNOHANG);
            if (result == pid || (result < 0 && errno == ECHILD))
            {
                pid = -1;
                return true;
            }
            return false;
        }

    private:
        std::filesystem::path path;
        pid_t pid = -1;
    };

}

namespace snowmoon
{
    struct kernel_session::connection
    {
        connection(const std::filesystem::path& launcher, std::function<bool()> cancelled)
            : stopping(std::move(cancelled)),
              wire(process.start(launcher)),
              session_id(xeus::make_header("kernel_info_request", "snowmoon", "").at("msg_id"))
        {
        }

        std::string send(const char* type, json content)
        {
            auto header = xeus::make_header(type, "snowmoon", session_id);
            const auto id = header.at("msg_id").get<std::string>();
            wire.send(header, content);
            return id;
        }

        json wait(const std::string& id, clock_type::time_point deadline, const output_sink& output,
                  const std::string& widget = {})
        {
            bool idle = false;
            json reply = widget.empty() ? json(nullptr) : json::object();
            while (clock_type::now() < deadline)
            {
                if (stopping()) throw std::runtime_error("Bridge stopping");
                if (process.exited()) throw std::runtime_error("LuaJIT kernel exited");
                auto event = wire.receive();
                if (!event || !event->header.is_object() || !event->content.is_object()) continue;
                const auto type = event->header.value("msg_type", "");
                const bool same_request = event->parent.is_object() && event->parent.value("msg_id", "") == id;
                // xeus attaches comm responses to the last execute request.
                const bool widget_reply = !widget.empty() && event->published && type == "comm_msg" &&
                                          event->content.value("comm_id", "") == widget;
                if (!same_request && !widget_reply) continue;
                if (!event->published) reply = std::move(event->content);
                else if (type == "status" && event->content.value("execution_state", "") == "idle") idle = true;
                else if (type == "stream" || type == "error" || type == "display_data" ||
                         type == "comm_open" || type == "comm_msg")
                    output({{"type", type}, {"content", std::move(event->content)}});
                if (idle && !reply.is_null()) return reply;
            }
            return nullptr;
        }

        void await_ready()
        {
            // An IOPub idle event proves the subscription is active before the first cell.
            const auto deadline = clock_type::now() + 5s;
            while (clock_type::now() < deadline)
            {
                const auto id = send("kernel_info_request", json::object());
                if (!wait(id, clock_type::now() + 300ms, [](json) {}).is_null()) return;
            }
            throw std::runtime_error("LuaJIT kernel did not start");
        }

        std::function<bool()> stopping;
        kernel_process process;
        jupyter_wire wire;
        std::string session_id;
    };

    kernel_session::kernel_session(const std::filesystem::path& launcher,
                                   std::function<bool()> stopping)
        : kernel(std::make_unique<connection>(launcher, std::move(stopping)))
    {
        kernel->await_ready();
    }

    kernel_session::~kernel_session() = default;

    json kernel_session::execute(const std::string& code, const output_sink& output)
    {
        const auto id = kernel->send("execute_request", {
            {"code", code}, {"silent", false}, {"store_history", true},
            {"allow_stdin", false}, {"stop_on_error", true}, {"user_expressions", json::object()},
        });
        auto result = kernel->wait(id, clock_type::now() + 60s, output);
        if (result.is_null()) throw std::runtime_error("Cell exceeded the 60-second execution limit");
        return result;
    }

    bool kernel_session::update_slider(const std::string& comm_id, double value, const output_sink& output)
    {
        const auto id = kernel->send("comm_msg", {{"comm_id", comm_id}, {"data", {{"value", value}}}});
        bool acknowledged = false;
        const auto result = kernel->wait(id, clock_type::now() + 5s, [&](json event)
        {
            if (event.at("type") == "comm_msg") acknowledged = true;
            output(std::move(event));
        }, comm_id);
        if (result.is_null()) throw std::runtime_error("Slider update timed out");
        return acknowledged;
    }
}
