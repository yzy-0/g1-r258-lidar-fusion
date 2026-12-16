cmake_minimum_required(VERSION 3.10)
project(g1_perception_fusion LANGUAGES CXX)
option(G1_FUSION_STANDALONE "Build the core and tests without ROS" OFF)
if(NOT G1_FUSION_STANDALONE)
  find_package(catkin REQUIRED COMPONENTS roscpp sensor_msgs std_msgs)
  catkin_package(INCLUDE_DIRS include LIBRARIES sparse_geom_supplement
    CATKIN_DEPENDS roscpp sensor_msgs std_msgs)
endif()
add_library(sparse_geom_supplement src/sparse_geom_supplement.cpp)
target_include_directories(sparse_geom_supplement PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(sparse_geom_supplement PUBLIC cxx_std_17)
set_target_properties(sparse_geom_supplement PROPERTIES CXX_EXTENSIONS OFF)
if(G1_FUSION_STANDALONE OR CATKIN_ENABLE_TESTING)
  enable_testing()
  add_executable(test_sparse_geom_supplement tests/test_sparse_geom_supplement.cpp)
  target_link_libraries(test_sparse_geom_supplement PRIVATE sparse_geom_supplement)
  add_test(NAME sparse_geom_supplement COMMAND test_sparse_geom_supplement)
  if(NOT G1_FUSION_STANDALONE)
    set(sparse_geom_test_results_dir "${CATKIN_TEST_RESULTS_DIR}/${PROJECT_NAME}")
    file(MAKE_DIRECTORY "${sparse_geom_test_results_dir}")
    catkin_run_tests_target(gtest test_sparse_geom_supplement
      test_sparse_geom_supplement.xml
      COMMAND "$<TARGET_FILE:test_sparse_geom_supplement> --junit ${sparse_geom_test_results_dir}/test_sparse_geom_supplement.xml"
      DEPENDENCIES test_sparse_geom_supplement)
  endif()
endif()
if(NOT G1_FUSION_STANDALONE)
  add_executable(sparse_geom_node src/sparse_geom_node.cpp)
  target_include_directories(sparse_geom_node PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(sparse_geom_node PRIVATE sparse_geom_supplement ${catkin_LIBRARIES})
  if(catkin_EXPORTED_TARGETS)
    add_dependencies(sparse_geom_node ${catkin_EXPORTED_TARGETS})
  endif()
  install(TARGETS sparse_geom_supplement sparse_geom_node
    ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
  install(DIRECTORY include/${PROJECT_NAME}/ DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION})
  install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
endif()
