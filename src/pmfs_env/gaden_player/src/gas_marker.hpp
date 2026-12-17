#pragma once

#include <algorithm>
#include <random>
#include <vector>

#include <gaden/Environment.hpp>
#include <gaden/datatypes/Filament.hpp>
#include <visualization_msgs/msg/marker.hpp>

// Volatile subscribers that arrive while simulation time is paused need one
// snapshot. Track demand separately for particles and source annotations.
class MarkerDemand
{
public:
    bool update(size_t subscribers, bool newFrame)
    {
        const bool publish = subscribers > 0 && (newFrame || subscribers > previous);
        previous = subscribers;
        return publish;
    }

private:
    size_t previous = 0;
};

// One small record per contributing filament or concentration cell. Select
// which points to draw across the whole frame before generating any jitter.
class GasMarkerSamples
{
public:
    void addFilaments(const std::vector<gaden::Filament>& filaments, const gaden::Environment::Description& grid,
                      bool thinHighYBoundary, const std_msgs::msg::ColorRGBA& color)
    {
        // The last Y layer is a single XZ plane (0.4 m cells in F4).
        std::vector<uint8_t> occupied;
        if (thinHighYBoundary)
            occupied.resize(static_cast<size_t>(grid.dimensions.x) * grid.dimensions.z);
        for (const auto& filament : filaments)
        {
            const auto& p = filament.position;
            if (thinHighYBoundary && p.y >= grid.maxCoord.y - grid.cellSize)
            {
                const gaden::Vector3i cell = (p - grid.minCoord) / grid.cellSize;
                if (cell.x < 0 || cell.x >= grid.dimensions.x || cell.z < 0 || cell.z >= grid.dimensions.z)
                    continue;
                auto& seen = occupied[cell.z * grid.dimensions.x + cell.x];
                if (seen)
                    continue;
                seen = 1;
                // Keep the representative at its true center, inside its voxel.
                add(p, 0, 1, color);
            }
            else
                add(p, filament.sigma / 100, 3, color);
        }
    }

    void add(const gaden::Vector3& center, float spread, size_t count, const std_msgs::msg::ColorRGBA& color)
    {
        total += count;
        samples.push_back({center, spread, total, color});
    }

    void render(visualization_msgs::msg::Marker& marker, size_t limit, std::mt19937& random) const
    {
        const size_t count = limit ? std::min(total, limit) : total;
        marker.points.reserve(count);
        marker.colors.reserve(count);
        std::uniform_real_distribution<float> jitter(-1.f, 1.f);
        auto sample = samples.begin();
        for (size_t i = 0; i < count; ++i)
        {
            // Include both ends of the plume instead of truncating newer filaments.
            const size_t index = count > 1 ? i * (total - 1) / (count - 1) : total / 2;
            while (sample->end <= index)
                ++sample;
            auto& point = marker.points.emplace_back();
            point.x = sample->center.x + sample->spread * jitter(random);
            point.y = sample->center.y + sample->spread * jitter(random);
            point.z = sample->center.z + sample->spread * jitter(random);
            marker.colors.push_back(sample->color);
        }
    }

private:
    struct Sample
    {
        gaden::Vector3 center;
        float spread;
        size_t end;
        std_msgs::msg::ColorRGBA color;
    };
    std::vector<Sample> samples;
    size_t total = 0;
};
