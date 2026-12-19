#include <gaden/EnvironmentConfigMetadata.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <gaden_msgs/msg/gas_in_cell.hpp>
#include <gaden_msgs/srv/gas_position.hpp>
#include <gaden_msgs/srv/wind_position.hpp>

#include <gaden/Scene.hpp>
#include "gas_marker.hpp"

class Player : public rclcpp::Node
{
public:
    Player();
    void run();

private:
    gaden_msgs::msg::GasInCell GetAllGasesSingleCell(float x, float y, float z, const std::vector<gaden::GasType>& gas_types);
    bool GetGasValue_srv(gaden_msgs::srv::GasPosition::Request::SharedPtr req, gaden_msgs::srv::GasPosition::Response::SharedPtr res);
    bool GetWindValue_srv(gaden_msgs::srv::WindPosition::Request::SharedPtr req, gaden_msgs::srv::WindPosition::Response::SharedPtr res);

    void displayCurrentGasDistribution(bool newFrame = true);
    void publishGasMarker();
    void publishSourceMarkers();
    void loadNodeParameters();
    void loadGadenProject();
    void initSimulations();
    void playOnSimulationClock(double framePeriod);

private:
    gaden::PlaybackSceneMetadata playbackMetadata;
    std::optional<size_t> lastPlaybackStep;
    std::optional<gaden::Scene> Scene;

    std::shared_ptr<gaden::EnvironmentConfiguration> environmentConfig;
    std::optional<gaden::EnvironmentConfigMetadata> gadenProject;
    std::string markerFrame;
    std::string sourceLabel;
    bool thinHighYBoundary = false;
    size_t maxVisualizationPoints = 0;
    std::mt19937 markerRandom;
    MarkerDemand gasDemand;
    MarkerDemand sourceDemand;

    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr sourceMarkerPub;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr gasMarkerPub;
};
