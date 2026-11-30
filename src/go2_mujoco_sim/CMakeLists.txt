cmake_minimum_required(VERSION 3.8)
project(go2_mujoco_sim)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(ros_interface "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_ros_interface.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_python/${PROJECT_NAME}")
  ament_add_pytest_test(commands "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_commands.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_python/${PROJECT_NAME}")
  ament_add_pytest_test(state_messages "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_state_messages.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_python/${PROJECT_NAME}")
  ament_add_pytest_test(livox_messages "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_livox_messages.py"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_python/${PROJECT_NAME}")
endif()

ament_package()
