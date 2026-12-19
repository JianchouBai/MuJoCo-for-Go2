#pragma once

#include <charconv>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gaden_player
{
inline std::filesystem::path resolveWindDirectory(const std::filesystem::path& resultsDirectory,
                                                  const std::filesystem::path& configured)
{
    if (!configured.empty())
    {
        if (!std::filesystem::is_directory(configured))
            throw std::runtime_error("Invalid wind_directory: " + configured.string());
        return configured;
    }

    // GADEN 3 projects share wind maps at the project level. Older recordings
    // can keep a wind subdirectory alongside their gas snapshots.
    const auto project = resultsDirectory.parent_path().parent_path().parent_path() / "wind";
    if (std::filesystem::exists(project))
        return project;
    const auto local = resultsDirectory / "wind";
    if (std::filesystem::exists(local))
        return local;
    throw std::runtime_error("Could not find wind files in " + project.string() + " or " + local.string());
}

// A gas snapshot stores a numeric windIndex, used directly as an array index.
// Directory iteration (and lexical sorting: 0, 1, 10, 2) cannot define that array.
inline std::vector<std::filesystem::path> numberedWindFiles(const std::filesystem::path& directory)
{
    constexpr std::string_view prefix = "wind_iteration_";
    std::map<size_t, std::filesystem::path> indexed;
    for (const auto& entry : std::filesystem::directory_iterator(directory))
    {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with(prefix))
            continue; // Unrelated metadata is not a wind frame.
        const std::string_view suffix(name.data() + prefix.size(), name.size() - prefix.size());
        size_t index = 0;
        const auto parsed = std::from_chars(suffix.data(), suffix.data() + suffix.size(), index);
        if (suffix.empty() || parsed.ec != std::errc{} || parsed.ptr != suffix.data() + suffix.size()
            || !entry.is_regular_file())
            throw std::runtime_error("Invalid numbered wind file: " + entry.path().string());
        if (!indexed.emplace(index, entry.path()).second)
            throw std::runtime_error("Duplicate wind index " + std::to_string(index) + " in " + directory.string());
    }
    if (indexed.empty())
        throw std::runtime_error("No wind_iteration_N files in " + directory.string());

    std::vector<std::filesystem::path> files;
    files.reserve(indexed.size());
    for (const auto& [index, path] : indexed)
    {
        if (index != files.size())
            throw std::runtime_error("Missing wind_iteration_" + std::to_string(files.size()) + " in " + directory.string());
        files.push_back(path);
    }
    return files;
}
} // namespace gaden_player
