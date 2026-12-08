#pragma once

#include <memory>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace xeus { struct xkernel_configuration; }

namespace snowmoon
{
    struct jupyter_event
    {
        bool published;
        nlohmann::json header;
        nlohmann::json parent;
        nlohmann::json content;
    };

    class jupyter_wire
    {
    public:
        explicit jupyter_wire(const xeus::xkernel_configuration& config);
        ~jupyter_wire();
        void send(const nlohmann::json& header, const nlohmann::json& content);
        std::optional<jupyter_event> receive();

    private:
        struct sockets;
        std::unique_ptr<sockets> state;
    };
}
