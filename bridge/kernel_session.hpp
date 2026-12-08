#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace snowmoon
{
    class kernel_session
    {
    public:
        using output_sink = std::function<void(nlohmann::json)>;

        explicit kernel_session(const std::filesystem::path& launcher,
                                std::function<bool()> stopping);
        ~kernel_session();

        nlohmann::json execute(const std::string& code, const output_sink& output);
        bool update_slider(const std::string& comm_id, double value, const output_sink& output);

    private:
        struct connection;
        std::unique_ptr<connection> kernel;
    };
}
