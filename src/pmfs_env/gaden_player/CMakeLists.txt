cmake_minimum_required(VERSION 3.5)
project(gaden_player)

set(CMAKE_BUILD_TYPE "Release") 
set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${CMAKE_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 ${CMAKE_CXX_FLAGS}")


set(CMAKE_CXX_STANDARD 20)


find_package(ament_cmake REQUIRED)
find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

ament_auto_add_executable(player src/simulation_player.cpp)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_playback_clock test/test_playback_clock.cpp)
  ament_target_dependencies(test_playback_clock gaden_common)
  ament_add_gtest(test_source_label test/test_source_label.cpp)
  ament_target_dependencies(test_source_label visualization_msgs)
  ament_add_gtest(test_gas_marker test/test_gas_marker.cpp)
  ament_target_dependencies(test_gas_marker gaden_common rclcpp visualization_msgs)
  ament_add_gtest(test_numbered_wind_files test/test_numbered_wind_files.cpp)
endif()

install(
  TARGETS player
  DESTINATION lib/${PROJECT_NAME}
)
ament_package()
