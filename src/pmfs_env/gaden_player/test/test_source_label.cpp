#include <gtest/gtest.h>
#include "../src/source_label.hpp"

TEST(SourceLabel, PublishesExactSourceWithOptionalElevatedAnnotation)
{
    visualization_msgs::msg::Marker source;
    source.header.frame_id = "gaden_f4";
    source.header.stamp.sec = 17;
    source.ns = "Gas_Dispersion";
    source.id = 2;
    source.type = source.CUBE;
    source.pose.position.x = 153.0;
    source.pose.position.y = 50.0;
    source.pose.position.z = 1.0;

    visualization_msgs::msg::MarkerArray output;
    output.markers.push_back(source);
    appendSourceLabel(output, source, "");
    ASSERT_EQ(output.markers.size(), 1u);
    appendSourceLabel(output, source, "F4 source");
    ASSERT_EQ(output.markers.size(), 2u);
    EXPECT_EQ(output.markers[0], source);
    const auto& label = output.markers[1];
    EXPECT_EQ(label.header, source.header);
    EXPECT_EQ(label.id, source.id);
    EXPECT_EQ(label.ns, "gas_source_labels");
    EXPECT_EQ(label.type, label.TEXT_VIEW_FACING);
    EXPECT_EQ(label.text, "F4 source");
    EXPECT_EQ(label.pose.position.x, source.pose.position.x);
    EXPECT_EQ(label.pose.position.y, source.pose.position.y);
    EXPECT_GT(label.pose.position.z, source.pose.position.z);
    EXPECT_EQ(label.pose.orientation.w, 1.0);
    EXPECT_EQ(label.scale.z, 0.75);
    EXPECT_EQ(label.color.a, 1.0f);
}
