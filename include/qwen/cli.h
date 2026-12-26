#pragma once

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace qwen::cli {

// Reject overflows and trailing characters instead of silently truncating values.
template <typename T = int>
T number(const std::string &option, const std::string &text) {
    T value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || text.front() == '-')
        throw std::invalid_argument("invalid value for " + option);
    return value;
}

inline void setApiKey(std::string &key, const std::string &option, const std::string &value) {
    if (!key.empty())
        throw std::invalid_argument("specify only one API key");
    constexpr size_t maxBytes = 4096;
    if (option == "--api-key-file") {
        std::ifstream input(value, std::ios::binary | std::ios::ate);
        if (!input || input.tellg() < 1 || input.tellg() > std::streamoff(maxBytes + 2))
            throw std::invalid_argument("invalid API key file");
        key.resize(static_cast<size_t>(input.tellg()));
        input.seekg(0);
        if (!input.read(key.data(), key.size()))
            throw std::invalid_argument("cannot read API key file");
        if (key.back() == '\n') {
            key.pop_back();
            if (!key.empty() && key.back() == '\r')
                key.pop_back();
        }
    } else {
        key = value;
    }
    if (key.empty() || key.size() > maxBytes ||
        !std::all_of(key.begin(), key.end(), [](unsigned char c) { return c >= 33 && c <= 126; }))
        throw std::invalid_argument("invalid API key");
}

inline std::string demoFile(const std::string &engine) {
    const auto bin = std::filesystem::canonical("/proc/self/exe").parent_path();
    const auto installed = bin.parent_path() / "share" / engine / "demo.html";
    return (std::filesystem::is_regular_file(installed) ? installed : bin / "assets/demo.html").string();
}

} // namespace qwen::cli
