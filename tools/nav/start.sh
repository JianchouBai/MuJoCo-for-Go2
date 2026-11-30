#!/usr/bin/env bash
# Start NavTest02's DDDMR global and local planners in the simulator's ROS domain.
# The navigation adapter publishes Funny's deskewed cloud on /livox/non_ground
# in its chip frame, and publishes base_link TF and body-frame /funny_odom.
set -e
map_dir=$(realpath "${1:?usage: bash tools/nav/start.sh MAP_DIRECTORY}")
test -s "$map_dir/ground.pcd"
test -s "$map_dir/obstacles.pcd"
source /opt/ros/humble/setup.bash
source /home/bjc/WorkSpace/ws_NavTest02/install/local_setup.bash
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-168}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$map_dir/roslog}"
mkdir -p "$ROS_LOG_DIR"
exec ros2 launch "$(dirname "$0")/flat_navigation.launch.py" \
    obstacles:="$map_dir/obstacles.pcd" ground:="$map_dir/ground.pcd"
