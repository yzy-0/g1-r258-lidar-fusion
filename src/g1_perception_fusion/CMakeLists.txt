cmake_minimum_required(VERSION 3.10)
project(g1_perception_fusion LANGUAGES CXX)
option(G1_FUSION_STANDALONE "Build the core and tests without ROS" OFF)
if(NOT G1_FUSION_STANDALONE)
  find_package(catkin REQUIRED COMPONENTS roscpp sensor_msgs std_msgs geometry_msgs visualization_msgs g1_perception_msgs)
  find_package(livox_ros_driver2 QUIET)
  catkin_package(INCLUDE_DIRS include LIBRARIES sparse_geom_supplement semantic_lidar_fusion
    CATKIN_DEPENDS roscpp sensor_msgs std_msgs geometry_msgs visualization_msgs g1_perception_msgs)
endif()
add_library(sparse_geom_supplement src/sparse_geom_supplement.cpp)
add_library(semantic_lidar_fusion src/semantic_lidar_fusion.cpp)
foreach(core_target sparse_geom_supplement semantic_lidar_fusion)
  target_include_directories(${core_target} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
  target_compile_features(${core_target} PUBLIC cxx_std_17)
  # Both core interfaces changed with the level-floor transform. Avoid loading pre-change ROS overlays.
  set_target_properties(${core_target} PROPERTIES CXX_EXTENSIONS OFF SOVERSION 2)
endforeach()
if(G1_FUSION_STANDALONE OR CATKIN_ENABLE_TESTING)
  enable_testing()
  add_executable(test_sparse_geom_supplement tests/test_sparse_geom_supplement.cpp)
  target_link_libraries(test_sparse_geom_supplement PRIVATE sparse_geom_supplement)
  add_test(NAME sparse_geom_supplement COMMAND test_sparse_geom_supplement)
  add_executable(test_semantic_lidar_fusion tests/test_semantic_lidar_fusion.cpp)
  target_link_libraries(test_semantic_lidar_fusion PRIVATE semantic_lidar_fusion)
  add_test(NAME semantic_lidar_fusion COMMAND test_semantic_lidar_fusion)
  if(NOT G1_FUSION_STANDALONE)
    set(sparse_geom_test_results_dir "${CATKIN_TEST_RESULTS_DIR}/${PROJECT_NAME}")
    file(MAKE_DIRECTORY "${sparse_geom_test_results_dir}")
    catkin_run_tests_target(gtest test_sparse_geom_supplement
      test_sparse_geom_supplement.xml
      COMMAND "$<TARGET_FILE:test_sparse_geom_supplement> --junit ${sparse_geom_test_results_dir}/test_sparse_geom_supplement.xml"
      DEPENDENCIES test_sparse_geom_supplement)
    catkin_run_tests_target(gtest test_semantic_lidar_fusion
      test_semantic_lidar_fusion.xml
      COMMAND "$<TARGET_FILE:test_semantic_lidar_fusion> --junit ${sparse_geom_test_results_dir}/test_semantic_lidar_fusion.xml"
      DEPENDENCIES test_semantic_lidar_fusion)
  endif()
endif()
if(NOT G1_FUSION_STANDALONE)
  add_executable(sparse_geom_node src/sparse_geom_node.cpp)
  target_include_directories(sparse_geom_node PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(sparse_geom_node PRIVATE sparse_geom_supplement ${catkin_LIBRARIES})
  add_executable(semantic_lidar_fusion_node src/semantic_lidar_fusion_node.cpp)
  target_include_directories(semantic_lidar_fusion_node PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(semantic_lidar_fusion_node PRIVATE semantic_lidar_fusion ${catkin_LIBRARIES})
  if(livox_ros_driver2_FOUND)
    target_compile_definitions(semantic_lidar_fusion_node PRIVATE G1_HAS_LIVOX_MSG)
    if(DEFINED livox_ros_driver2_INCLUDE_DIRS)
      target_include_directories(semantic_lidar_fusion_node PRIVATE ${livox_ros_driver2_INCLUDE_DIRS})
    endif()
    if(DEFINED livox_ros_driver2_LIBRARIES)
      target_link_libraries(semantic_lidar_fusion_node PRIVATE ${livox_ros_driver2_LIBRARIES})
    endif()
  endif()
  if(catkin_EXPORTED_TARGETS)
    add_dependencies(sparse_geom_node ${catkin_EXPORTED_TARGETS})
    add_dependencies(semantic_lidar_fusion_node ${catkin_EXPORTED_TARGETS})
  endif()
  install(TARGETS sparse_geom_supplement semantic_lidar_fusion sparse_geom_node semantic_lidar_fusion_node
    ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
  install(DIRECTORY include/${PROJECT_NAME}/ DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION})
  install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
endif()
