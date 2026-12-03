cmake_minimum_required(VERSION 3.8)
project(pmfs_env)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch scenarios DESTINATION share/${PROJECT_NAME})

ament_package()
