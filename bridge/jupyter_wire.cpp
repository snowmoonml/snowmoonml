#include "jupyter_wire.hpp"

#include <array>
#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <openssl/crypto.h>
#include <openssl/hmac.h>
#include <zmq.h>

#include "xeus/xkernel_configuration.hpp"
#include "xeus-zmq/xmiddleware.hpp"

namespace
{
    using nlohmann::json;
    constexpr char delimiter[] = "<IDS|MSG>";
    constexpr std::int64_t max_frame = 8 * 1024 * 1024;

    void check(int result)
    {
        if (result < 0) throw std::runtime_error(zmq_strerror(zmq_errno()));
    }

    void* require(void* pointer)
    {
        if (!pointer) check(-1);
        return pointer;
    }

    std::string signature(const std::string& key, const std::string& message)
    {
        std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
        unsigned size = 0;
        if (!HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()),
                  reinterpret_cast<const unsigned char*>(message.data()), message.size(),
                  digest.data(), &size))
            throw std::runtime_error("Unable to sign Jupyter message");
        constexpr char hex[] = "0123456789abcdef";
        std::string text;
        text.reserve(size * 2);
        for (unsigned i = 0; i < size; ++i)
        {
            text += hex[digest[i] >> 4];
            text += hex[digest[i] & 15];
        }
        return text;
    }

    struct frame
    {
        zmq_msg_t data;
        frame() { check(zmq_msg_init(&data)); }
        ~frame() { zmq_msg_close(&data); }
        frame(const frame&) = delete;
        frame& operator=(const frame&) = delete;
    };

    snowmoon::jupyter_event read(void* socket, bool published, const std::string& key)
    {
        std::vector<std::string> parts;
        bool more;
        do
        {
            if (parts.size() >= 16) throw std::runtime_error("Too many Jupyter message frames");
            frame part;
            check(zmq_msg_recv(&part.data, socket, 0));
            const auto size = zmq_msg_size(&part.data);
            parts.emplace_back(size ? static_cast<const char*>(zmq_msg_data(&part.data)) : "", size);
            more = zmq_msg_more(&part.data) != 0;
        } while (more);

        const size_t start = published ? 1 : 0;
        if (parts.size() < start + 6 || parts[start] != delimiter)
            throw std::runtime_error("Invalid Jupyter message frame");
        const auto& header = parts[start + 2];
        const auto& parent = parts[start + 3];
        const auto& metadata = parts[start + 4];
        const auto& content = parts[start + 5];
        const auto expected = signature(key, header + parent + metadata + content);
        const auto& actual = parts[start + 1];
        if (actual.size() != expected.size() || CRYPTO_memcmp(actual.data(), expected.data(), expected.size()) != 0)
            throw std::runtime_error("Invalid Jupyter message signature");
        return {published, json::parse(header), json::parse(parent), json::parse(content)};
    }
}

namespace snowmoon
{
    struct jupyter_wire::sockets
    {
        std::unique_ptr<void, decltype(&zmq_ctx_term)> context{require(zmq_ctx_new()), zmq_ctx_term};
        std::unique_ptr<void, decltype(&zmq_close)> shell{require(zmq_socket(context.get(), ZMQ_DEALER)), zmq_close};
        std::unique_ptr<void, decltype(&zmq_close)> iopub{require(zmq_socket(context.get(), ZMQ_SUB)), zmq_close};
        std::string key;

        explicit sockets(const xeus::xkernel_configuration& config) : key(config.m_key)
        {
            const int linger = 0;
            const int timeout = 1000;
            for (void* socket : {shell.get(), iopub.get()})
            {
                check(zmq_setsockopt(socket, ZMQ_LINGER, &linger, sizeof(linger)));
                check(zmq_setsockopt(socket, ZMQ_MAXMSGSIZE, &max_frame, sizeof(max_frame)));
                check(zmq_setsockopt(socket, ZMQ_SNDTIMEO, &timeout, sizeof(timeout)));
            }
            check(zmq_setsockopt(iopub.get(), ZMQ_SUBSCRIBE, "", 0));
            check(zmq_connect(shell.get(), xeus::get_end_point(config.m_transport, config.m_ip, config.m_shell_port).c_str()));
            check(zmq_connect(iopub.get(), xeus::get_end_point(config.m_transport, config.m_ip, config.m_iopub_port).c_str()));
        }
    };

    jupyter_wire::jupyter_wire(const xeus::xkernel_configuration& config)
        : state(std::make_unique<sockets>(config)) {}

    jupyter_wire::~jupyter_wire() = default;

    void jupyter_wire::send(const json& header, const json& content)
    {
        const auto head = header.dump();
        const auto body = content.dump();
        const std::array<std::string, 6> frames{
            delimiter, signature(state->key, head + "{}{}" + body), head, "{}", "{}", body,
        };
        for (size_t i = 0; i < frames.size(); ++i)
            check(zmq_send(state->shell.get(), frames[i].data(), frames[i].size(),
                           i + 1 < frames.size() ? ZMQ_SNDMORE : 0));
    }

    std::optional<jupyter_event> jupyter_wire::receive()
    {
        zmq_pollitem_t items[]{
            {state->shell.get(), 0, ZMQ_POLLIN, 0}, {state->iopub.get(), 0, ZMQ_POLLIN, 0},
        };
        const int ready = zmq_poll(items, 2, 25);
        if (ready < 0 && zmq_errno() == EINTR) return std::nullopt;
        check(ready);
        if (items[0].revents & ZMQ_POLLIN) return read(state->shell.get(), false, state->key);
        if (items[1].revents & ZMQ_POLLIN) return read(state->iopub.get(), true, state->key);
        return std::nullopt;
    }
}
