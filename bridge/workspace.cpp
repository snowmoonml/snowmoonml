#include "workspace.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <civetweb.h>
#include <nlohmann/json.hpp>
#include <openssl/rand.h>

namespace
{
    using nlohmann::json;
    constexpr int directory_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    constexpr std::string_view upload_prefix = ".snowmoon-upload-";

    struct http_error : std::runtime_error
    {
        http_error(int status, const char* message) : std::runtime_error(message), status(status) {}
        int status;
    };

    [[noreturn]] void path_error(int error)
    {
        if (error == ENOENT || error == ENOTDIR) throw http_error(404, "Workspace path was not found.");
        if (error == EACCES || error == EPERM || error == ELOOP)
            throw http_error(403, "Workspace path is inaccessible.");
        if (error == EEXIST) throw http_error(409, "A file with that name already exists.");
        if (error == ENOSPC || error == EDQUOT) throw http_error(507, "The workspace has no space for this file.");
        if (error == ENAMETOOLONG) throw http_error(400, "The file name is too long.");
        throw std::system_error(error, std::generic_category());
    }

    class file_descriptor
    {
    public:
        explicit file_descriptor(int value) : fd(value)
        {
            if (fd < 0) path_error(errno);
        }

        ~file_descriptor() { if (fd >= 0) close(fd); }
        file_descriptor(file_descriptor&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
        file_descriptor& operator=(file_descriptor&& other) noexcept
        {
            std::swap(fd, other.fd);
            return *this;
        }
        int get() const { return fd; }
        int release() { return std::exchange(fd, -1); }

    private:
        int fd;
    };

    std::string_view header(const mg_connection* connection, const char* key)
    {
        const char* value = mg_get_header(connection, key);
        return value ? std::string_view(value) : std::string_view{};
    }

    int send_json(mg_connection* connection, int status, const json& payload)
    {
        const auto body = payload.dump(-1, ' ', false, json::error_handler_t::replace);
        mg_response_header_start(connection, status);
        mg_response_header_add(connection, "Content-Type", "application/json", -1);
        mg_response_header_add(connection, "Cache-Control", "no-store", -1);
        mg_response_header_add(connection, "X-Content-Type-Options", "nosniff", -1);
        mg_response_header_add(connection, "Cross-Origin-Resource-Policy", "same-origin", -1);
        const auto size = std::to_string(body.size());
        mg_response_header_add(connection, "Content-Length", size.c_str(), -1);
        mg_response_header_send(connection);
        mg_write(connection, body.data(), body.size());
        return status;
    }

    std::vector<std::string> path_parts(const char* query)
    {
        if (!query) return {};
        const auto size = std::strlen(query);
        std::string decoded(size + 1, '\0');
        const int length = mg_get_var(query, size, "path", decoded.data(), decoded.size());
        if (length == -1) return {};
        if (length < 0) throw http_error(400, "Invalid workspace path.");
        decoded.resize(static_cast<size_t>(length));
        if (decoded.empty()) return {};
        if (decoded.find('\0') != std::string::npos || decoded.back() == '/')
            throw http_error(400, "Invalid workspace path.");

        std::vector<std::string> parts;
        for (size_t start = 0; start < decoded.size();)
        {
            const auto end = decoded.find('/', start);
            auto part = decoded.substr(start, end == std::string::npos ? end : end - start);
            if (part.empty() || part == "." || part == ".." ||
                part.compare(0, upload_prefix.size(), upload_prefix) == 0)
                throw http_error(400, "Invalid workspace path.");
            parts.push_back(std::move(part));
            if (end == std::string::npos) break;
            start = end + 1;
        }
        return parts;
    }

    file_descriptor open_directory(int root, const std::vector<std::string>& parts, size_t count)
    {
        file_descriptor fd(openat(root, ".", directory_flags));
        for (size_t index = 0; index < count; ++index)
            fd = file_descriptor(openat(fd.get(), parts[index].c_str(), directory_flags));
        return fd;
    }

    struct entry
    {
        std::string name;
        bool directory;
    };

    json list_directory(file_descriptor directory)
    {
        std::unique_ptr<DIR, decltype(&closedir)> stream(fdopendir(directory.get()), closedir);
        if (!stream) path_error(errno);
        directory.release();
        std::vector<entry> entries;
        for (;;)
        {
            errno = 0;
            const auto* item = readdir(stream.get());
            if (!item)
            {
                if (errno) path_error(errno);
                break;
            }

            const std::string filename = item->d_name;
            if (filename == "." || filename == ".." ||
                filename.compare(0, upload_prefix.size(), upload_prefix) == 0) continue;
            // A JSON pathname sent to the browser must round-trip as UTF-8.
            try { (void)json(filename).dump(); }
            catch (const json::type_error&) { continue; }
            struct stat info{};
            if (fstatat(dirfd(stream.get()), filename.c_str(), &info, AT_SYMLINK_NOFOLLOW) != 0) continue;
            if (S_ISREG(info.st_mode) || S_ISDIR(info.st_mode))
                entries.push_back({filename, S_ISDIR(info.st_mode)});
        }
        std::sort(entries.begin(), entries.end(), [](const entry& left, const entry& right)
        {
            if (left.directory != right.directory) return left.directory;
            return left.name < right.name;
        });
        auto result = json::array();
        for (const auto& item : entries)
            result.push_back({{"name", item.name}, {"kind", item.directory ? "directory" : "file"}});
        return result;
    }

    std::string encoded_filename(std::string_view filename)
    {
        constexpr char digits[] = "0123456789ABCDEF";
        std::string result;
        for (const unsigned char value : filename)
        {
            result += '%';
            result += digits[value >> 4];
            result += digits[value & 15];
        }
        return result;
    }

    int download(mg_connection* connection, int directory, const std::string& filename)
    {
        file_descriptor file(openat(directory, filename.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
        struct stat info{};
        if (fstat(file.get(), &info) != 0) path_error(errno);
        if (!S_ISREG(info.st_mode)) throw http_error(404, "Workspace file was not found.");

        const auto disposition = "attachment; filename*=UTF-8''" + encoded_filename(filename);
        const auto length = std::to_string(info.st_size);
        mg_response_header_start(connection, 200);
        mg_response_header_add(connection, "Content-Type", "application/octet-stream", -1);
        mg_response_header_add(connection, "Content-Disposition", disposition.c_str(), -1);
        mg_response_header_add(connection, "Content-Length", length.c_str(), -1);
        mg_response_header_add(connection, "Cache-Control", "no-store", -1);
        mg_response_header_add(connection, "X-Content-Type-Options", "nosniff", -1);
        mg_response_header_add(connection, "Cross-Origin-Resource-Policy", "same-origin", -1);
        mg_response_header_add(connection, "Connection", "close", -1);
        if (mg_response_header_send(connection) < 0) return 200;

        std::array<char, 64 * 1024> buffer;
        auto remaining = info.st_size;
        while (remaining > 0)
        {
            const auto count = read(file.get(), buffer.data(), static_cast<size_t>(std::min<off_t>(remaining, buffer.size())));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0 || mg_write(connection, buffer.data(), static_cast<size_t>(count)) != count) break;
            remaining -= count;
        }
        return 200;
    }

    std::string staging_name()
    {
        std::array<unsigned char, 12> random;
        if (RAND_bytes(random.data(), random.size()) != 1) throw std::runtime_error("Unable to name upload");
        constexpr char digits[] = "0123456789abcdef";
        std::string name(upload_prefix);
        for (const auto value : random)
        {
            name += digits[value >> 4];
            name += digits[value & 15];
        }
        return name;
    }

    void upload(mg_connection* connection, int directory, const std::string& filename, long long remaining)
    {
        if (remaining < 0) throw http_error(411, "The upload needs a content length.");
        struct stat existing{};
        if (fstatat(directory, filename.c_str(), &existing, AT_SYMLINK_NOFOLLOW) == 0)
            throw http_error(409, "A file with that name already exists.");
        if (errno != ENOENT) path_error(errno);

        const auto staging = staging_name();
        file_descriptor file(openat(directory, staging.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
        struct cleanup
        {
            int directory;
            const std::string& filename;
            ~cleanup() { unlinkat(directory, filename.c_str(), 0); }
        } remove_staging{directory, staging};

        std::array<char, 64 * 1024> buffer;
        while (remaining > 0)
        {
            const int count = mg_read(connection, buffer.data(), static_cast<size_t>(std::min<long long>(remaining, buffer.size())));
            if (count <= 0) throw http_error(400, "The upload was interrupted.");
            for (int offset = 0; offset < count;)
            {
                const auto written = write(file.get(), buffer.data() + offset, static_cast<size_t>(count - offset));
                if (written < 0 && errno == EINTR) continue;
                if (written < 0) path_error(errno);
                if (written == 0) throw std::runtime_error("Unable to write upload");
                offset += static_cast<int>(written);
            }
            remaining -= count;
        }
        if (fsync(file.get()) != 0) path_error(errno);
        if (linkat(directory, staging.c_str(), directory, filename.c_str(), 0) != 0) path_error(errno);
    }
}

namespace snowmoon
{
    workspace::workspace(std::string name) : root(open(".", directory_flags)), name(std::move(name))
    {
        if (root < 0) throw std::system_error(errno, std::generic_category(), "opening workspace");
    }

    workspace::~workspace() { close(root); }

    int workspace::handle(mg_connection* connection, std::string_view origin) const
    {
        const auto& request = *mg_get_request_info(connection);
        const std::string_view uri(request.local_uri);
        const std::string_view method(request.request_method);
        try
        {
            const auto caller = header(connection, "Origin");
            const auto site = header(connection, "Sec-Fetch-Site");
            if ((!caller.empty() && caller != origin) ||
                (!site.empty() && site != "same-origin" && site != "none") ||
                (method == "POST" && (caller != origin || header(connection, "X-Snowmoon-Workspace") != "1")))
                throw http_error(403, "Use the Snowmoon workspace from its own page.");

            const auto parts = path_parts(request.query_string);
            if (uri == "/workspace" && method == "GET")
                return send_json(connection, 200, {
                    {"name", name}, {"entries", list_directory(open_directory(root, parts, parts.size()))},
                });
            if (uri != "/workspace/file") throw http_error(404, "Workspace route not found.");
            if (parts.empty()) throw http_error(400, "Choose a workspace file.");
            const auto directory = open_directory(root, parts, parts.size() - 1);
            if (method == "GET") return download(connection, directory.get(), parts.back());
            if (method == "POST")
            {
                upload(connection, directory.get(), parts.back(), request.content_length);
                return send_json(connection, 201, {{"name", parts.back()}});
            }
            throw http_error(405, "Unsupported workspace request.");
        }
        catch (const http_error& failure)
        {
            return send_json(connection, failure.status, {{"error", failure.what()}});
        }
        catch (const std::exception&)
        {
            return send_json(connection, 500, {{"error", "Could not access the workspace file."}});
        }
    }
}
