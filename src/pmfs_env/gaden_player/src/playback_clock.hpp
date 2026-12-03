#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gaden/datatypes/LoopConfig.hpp>

// A recorded snapshot is held for one period of ROS simulation time. Deriving
// the step from time zero keeps a late-started player aligned with Gazebo.
class PlaybackClock
{
public:
    explicit PlaybackClock(double periodSeconds)
    {
        const double period = periodSeconds * 1e9;
        if (!std::isfinite(period) || period < 1 || period >= std::numeric_limits<int64_t>::max())
            throw std::invalid_argument("playback_frame_period_s must represent a positive nanosecond duration");
        periodNs = std::llround(period);
    }

    size_t step(int64_t rosTimeNs) const
    {
        return rosTimeNs > 0 ? static_cast<size_t>(rosTimeNs / periodNs) : 0;
    }

    static size_t iteration(size_t initial, size_t step, const gaden::LoopConfig& loop)
    {
        if (!loop.loop || loop.from > loop.to || step == 0)
            return initial + step;
        if (initial <= loop.to && step <= loop.to - initial)
            return initial + step;

        const size_t firstLoopStep = initial <= loop.to ? loop.to - initial + 1 : 1;
        return loop.from + (step - firstLoopStep) % (loop.to - loop.from + 1);
    }

private:
    int64_t periodNs;
};
