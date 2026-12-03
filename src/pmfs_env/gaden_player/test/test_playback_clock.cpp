#include <gtest/gtest.h>
#include "../src/playback_clock.hpp"

TEST(PlaybackClock, UsesSimulationTimeAndInclusiveLoopEndpoints)
{
    const gaden::LoopConfig loop{true, 0, 1799};
    const PlaybackClock clock(0.5);
    auto frame = [&](int64_t nanoseconds) {
        return clock.iteration(0, clock.step(nanoseconds), loop);
    };
    EXPECT_EQ(frame(0), 0u);
    EXPECT_EQ(frame(499999999), 0u);
    EXPECT_EQ(frame(500000000), 1u);
    EXPECT_EQ(frame(500000000), 1u);
    EXPECT_EQ(frame(899500000000), 1799u);
    EXPECT_EQ(frame(900000000000), 0u);
    EXPECT_EQ(frame(0), 0u);
}

TEST(PlaybackClock, PreservesInitialFrameAndConfiguredLoopStart)
{
    const PlaybackClock clock(0.5);
    const gaden::LoopConfig loop{true, 7, 10};
    EXPECT_EQ(clock.iteration(2, 8, loop), 10u);
    EXPECT_EQ(clock.iteration(2, 9, loop), 7u);
    EXPECT_EQ(clock.iteration(8, 7, loop), 7u);
    EXPECT_EQ(clock.iteration(2, 50, gaden::LoopConfig{}), 52u);
    EXPECT_THROW(PlaybackClock(0.), std::invalid_argument);
    EXPECT_THROW(PlaybackClock(-0.5), std::invalid_argument);
}
