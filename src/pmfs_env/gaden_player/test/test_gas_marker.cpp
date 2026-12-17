#include <gtest/gtest.h>

#include "../src/gas_marker.hpp"

namespace
{
const gaden::Environment::Description grid{{465, 410, 23}, {0, 0, 0}, {186, 164, 9}, 0.4f};
const std_msgs::msg::ColorRGBA color;
}

TEST(GasMarker, SkipsUnobservedFramesAndRefreshesOnceWhenSubscribedDuringPause)
{
    MarkerDemand gas, source;
    EXPECT_FALSE(gas.update(0, true));
    EXPECT_TRUE(source.update(1, true));
    EXPECT_TRUE(gas.update(1, false));
    EXPECT_FALSE(source.update(1, false));
    EXPECT_FALSE(gas.update(1, false));
    EXPECT_TRUE(gas.update(2, false));
    EXPECT_FALSE(gas.update(1, false));
    EXPECT_TRUE(gas.update(1, true));
    EXPECT_FALSE(gas.update(0, true));
    EXPECT_TRUE(gas.update(1, false));
}

TEST(GasMarker, OnlyMergesFilamentsInTheSameHighYVoxel)
{
    const std::vector<gaden::Filament> filaments{
        {10.1f, 163.59f, 1.0f, 0}, {10.2f, 163.59f, 1.0f, 0},
        {10.1f, 163.6f, 1.0f, 110}, {10.2f, 163.99f, 1.0f, 120},
        {10.1f, 163.9f, 1.5f, 90}, {10.7f, 163.9f, 1.0f, 85}};
    GasMarkerSamples samples;
    samples.addFilaments(filaments, grid, true, color);
    std::mt19937 random;
    visualization_msgs::msg::Marker marker;
    samples.render(marker, 15000, random);
    ASSERT_EQ(marker.points.size(), 9u);
    EXPECT_EQ(marker.colors.size(), 9u);
    for (size_t i = 0; i < 6; ++i)
        EXPECT_FLOAT_EQ(marker.points[i].y, 163.59f);
    EXPECT_FLOAT_EQ(marker.points[6].y, 163.6f);
    EXPECT_FLOAT_EQ(marker.points[7].z, 1.5f);
    EXPECT_FLOAT_EQ(marker.points[8].x, 10.7f);
}

TEST(GasMarker, DisabledLimitsRetainThreePointsPerFilament)
{
    GasMarkerSamples samples;
    samples.addFilaments({{1, 163.8f, 1, 20}, {1, 163.9f, 1, 20}}, grid, false, color);
    std::mt19937 random;
    visualization_msgs::msg::Marker marker;
    samples.render(marker, 0, random);
    ASSERT_EQ(marker.points.size(), 6u);
    EXPECT_EQ(marker.colors.size(), 6u);
    EXPECT_NE(marker.points.front().x, marker.points.back().x);
    for (const auto& point : marker.points)
        EXPECT_NEAR(point.x, 1.0, 0.201);
}

TEST(GasMarker, GlobalBudgetSpansTheWholePlumeAndKeepsColorsAligned)
{
    GasMarkerSamples samples;
    std_msgs::msg::ColorRGBA red, blue;
    red.r = 1.0f;
    blue.b = 1.0f;
    samples.addFilaments({{1, 2, 0, 0}, {2, 2, 0, 0}}, grid, true, red);
    samples.addFilaments({{3, 2, 0, 0}, {4, 2, 0, 0}}, grid, true, blue);
    std::mt19937 random;
    visualization_msgs::msg::Marker marker;
    samples.render(marker, 4, random);
    ASSERT_EQ(marker.points.size(), 4u);
    ASSERT_EQ(marker.colors.size(), 4u);
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(marker.points[i].x, i + 1);
        EXPECT_EQ(marker.colors[i], i < 2 ? red : blue);
    }
}

TEST(GasMarker, EmptyInputAndSinglePointBudgetAreValid)
{
    GasMarkerSamples samples;
    std::mt19937 random;
    visualization_msgs::msg::Marker marker;
    samples.render(marker, 1, random);
    EXPECT_TRUE(marker.points.empty());
    samples.addFilaments({{10, 12, 4, 0}}, grid, true, color);
    samples.render(marker, 1, random);
    ASSERT_EQ(marker.points.size(), 1u);
    EXPECT_EQ(marker.points.front().x, 10);
    EXPECT_EQ(marker.colors.size(), 1u);
}
