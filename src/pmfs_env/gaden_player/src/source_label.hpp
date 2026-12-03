#pragma once

#include <string>
#include <utility>
#include <visualization_msgs/msg/marker_array.hpp>

inline void appendSourceLabel(visualization_msgs::msg::MarkerArray& markers,
                              const visualization_msgs::msg::Marker& source,
                              const std::string& text)
{
    if (text.empty())
        return;

    visualization_msgs::msg::Marker label;
    label.header = source.header;
    label.ns = "gas_source_labels";
    label.id = source.id;
    label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    label.action = visualization_msgs::msg::Marker::ADD;
    label.pose.position = source.pose.position;
    label.pose.position.z += 0.85;
    label.pose.orientation.w = 1.0;
    label.scale.z = 0.75;
    label.color.r = 1.0f;
    label.color.g = 0.55f;
    label.color.b = 1.0f;
    label.color.a = 1.0f;
    label.text = text;
    markers.markers.push_back(std::move(label));
}
