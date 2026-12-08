#include "assets.hpp"
#include "kernel_session.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>

#include <civetweb.h>
#include <openssl/rand.h>

namespace
{
    using nlohmann::json;
    using namespace std::chrono_literals;
    std::atomic<bool> stopping{false};
    static_assert(decltype(stopping)::is_always_lock_free);

    void stop(int) { stopping.store(true, std::memory_order_relaxed); }

    struct options
    {
        std::filesystem::path launcher;
        std::string host;
        std::string origin;
    };

    struct browser_session
    {
        std::unique_ptr<snowmoon::kernel_session> kernel;
    };

    std::string_view header(const mg_connection* connection, const char* key)
    {
        const char* value = mg_get_header(connection, key);
        return value ? std::string_view(value) : std::string_view{};
    }

    int asset(mg_connection* connection, void* data)
    {
        const auto& config = *static_cast<const options*>(data);
        const auto& request = *mg_get_request_info(connection);
        if (header(connection, "Host") != config.host)
        {
            mg_send_http_error(connection, 403, "%s", "Use the loopback address shown at startup.");
            return 403;
        }
        if (std::string_view(request.request_method) != "GET")
        {
            mg_send_http_error(connection, 405, "%s", "Only GET is supported.");
            return 405;
        }
        const std::string_view uri(request.local_uri);
        const auto& files = snowmoon::assets::files;
        const auto file = std::find_if(std::begin(files), std::end(files),
                                      [uri](const auto& entry) { return entry.path == uri; });
        if (file == std::end(files))
        {
            mg_send_http_error(connection, 404, "%s", "Not found");
            return 404;
        }
        auto content = file->content;
        std::string page;
        std::string style_nonce;
        if (uri == "/")
        {
            unsigned char bytes[16];
            if (RAND_bytes(bytes, sizeof(bytes)) != 1)
            {
                mg_send_http_error(connection, 500, "%s", "Unable to prepare notebook page.");
                return 500;
            }
            constexpr char hex[] = "0123456789abcdef";
            std::string nonce;
            for (unsigned char byte : bytes)
            {
                nonce += hex[byte >> 4];
                nonce += hex[byte & 15];
            }
            constexpr std::string_view placeholder = "SNOWMOON_STYLE_NONCE";
            const auto position = content.find(placeholder);
            if (position == std::string_view::npos)
            {
                mg_send_http_error(connection, 500, "%s", "Notebook page is missing its editor style marker.");
                return 500;
            }
            page = content;
            page.replace(position, placeholder.size(), nonce);
            content = page;
            style_nonce = " 'nonce-" + nonce + "'";
        }
        mg_printf(connection,
                  "HTTP/1.1 200 OK\r\nContent-Type: %s; charset=utf-8\r\nContent-Length: %zu\r\n"
                  "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
                  "Content-Security-Policy: default-src 'self'; script-src 'self'; "
                  "style-src 'self'%s; img-src data:; connect-src ws://%s; "
                  "frame-ancestors 'none'; base-uri 'none'\r\n\r\n",
                  file->type.data(), content.size(), style_nonce.c_str(), config.host.c_str());
        mg_write(connection, content.data(), content.size());
        return 200;
    }

    int connect(const mg_connection* connection, void* data)
    {
        const auto& config = *static_cast<const options*>(data);
        const auto& request = *mg_get_request_info(connection);
        return std::string_view(request.local_uri) == "/session" &&
               header(connection, "Host") == config.host &&
               header(connection, "Origin") == config.origin ? 0 : 1;
    }

    bool send(mg_connection* connection, const json& message)
    {
        const auto payload = message.dump(-1, ' ', false, json::error_handler_t::replace);
        return mg_websocket_write(connection, MG_WEBSOCKET_OPCODE_TEXT,
                                  payload.data(), payload.size()) > 0;
    }

    int receive(mg_connection* connection, int bits, char* buffer, size_t size, void* data)
    {
        constexpr int final_text = 0x80 | MG_WEBSOCKET_OPCODE_TEXT;
        if (bits != final_text || size > 128 * 1024) return 0;

        auto* session = static_cast<browser_session*>(mg_get_user_connection_data(connection));
        try
        {
            if (!session)
            {
                session = new browser_session;
                mg_set_user_connection_data(connection, session);
            }
            const auto request = json::parse(buffer, buffer + size, nullptr, false);
            if (!request.is_object() || !request.contains("type") || !request["type"].is_string())
                return send(connection, {{"type", "bridge_error"}, {"message", "Invalid request"}});

            if (request["type"] == "reset")
            {
                session->kernel.reset();
                return send(connection, {{"type", "reset"}});
            }

            const auto output = [connection](json event)
            {
                if (!send(connection, event)) throw std::runtime_error("Browser disconnected");
            };
            if (request["type"] == "slider")
            {
                const auto id = request.find("id");
                const auto value = request.find("value");
                if (!session->kernel || id == request.end() || !id->is_string() ||
                    value == request.end() || !value->is_number())
                    return send(connection, {{"type", "bridge_error"}, {"message", "Invalid slider update"}});
                const auto& comm = id->get_ref<const std::string&>();
                const auto number = value->get<double>();
                if (comm.size() != 32 || comm.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos ||
                    !std::isfinite(number))
                    return send(connection, {{"type", "bridge_error"}, {"message", "Invalid slider update"}});
                const bool acknowledged = session->kernel->update_slider(comm, number, output);
                return send(connection, {{"type", "slider_done"}, {"status", acknowledged ? "ok" : "error"}});
            }
            if (request["type"] != "execute" || !request.contains("code") || !request["code"].is_string())
                return send(connection, {{"type", "bridge_error"}, {"message", "Expected Lua cell code"}});

            const auto& config = *static_cast<const options*>(data);
            if (!session->kernel)
                session->kernel = std::make_unique<snowmoon::kernel_session>(
                    config.launcher, [] { return stopping.load(std::memory_order_relaxed); });
            const auto result = session->kernel->execute(request["code"].get_ref<const std::string&>(), output);
            return send(connection, {{"type", "done"}, {"status", result.value("status", "error")}});
        }
        catch (const std::exception& error)
        {
            if (session) session->kernel.reset();
            try
            {
                return send(connection, {{"type", "bridge_error"}, {"message", error.what()}});
            }
            catch (...)
            {
                return 0;
            }
        }
    }

    void close(const mg_connection* connection, void*)
    {
        auto* session = static_cast<browser_session*>(mg_get_user_connection_data(connection));
        mg_set_user_connection_data(connection, nullptr);
        delete session;
    }
}

int main(int argc, char** argv)
{
    try
    {
        int port = 8765;
        if (argc > 2) throw std::runtime_error("Usage: snowmoon-bridge [port]");
        if (argc == 2)
        {
            const std::string_view arg(argv[1]);
            const auto result = std::from_chars(arg.begin(), arg.end(), port);
            if (result.ec != std::errc{} || result.ptr != arg.end() || port < 1 || port > 65535)
                throw std::runtime_error("Port must be an integer from 1 to 65535");
        }

        options config;
        config.launcher = std::filesystem::canonical(argv[0]).parent_path() / "snowmoon-kernel";
        const auto listen = "127.0.0.1:" + std::to_string(port);
        config.host = port == 80 ? "127.0.0.1" : listen;
        config.origin = "http://" + config.host;
        const char* settings[]{"listening_ports", listen.c_str(), "num_threads", "8",
                               "request_timeout_ms", "5000", "enable_websocket_ping_pong", "yes", nullptr};
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        std::unique_ptr<mg_context, decltype(&mg_stop)> server(mg_start(nullptr, nullptr, settings), mg_stop);
        if (!server) throw std::runtime_error("Could not start server at " + config.origin);
        mg_set_request_handler(server.get(), "/", asset, &config);
        mg_set_websocket_handler(server.get(), "/session", connect, nullptr, receive, close, &config);
        std::cout << "SnowMoon Notebook: " << config.origin << std::endl;
        while (!stopping.load(std::memory_order_relaxed)) std::this_thread::sleep_for(100ms);
    }
    catch (const std::exception& error)
    {
        std::cerr << "snowmoon-bridge: " << error.what() << '\n';
        return 1;
    }
}
