find_package(GTest REQUIRED)
include(GoogleTest)

if(ZEBRA_POSE_BUILD_GT_ENCODER)
  add_executable(test_surface_encoder test_surface_encoder.cpp)
  target_link_libraries(test_surface_encoder PRIVATE zebra_pose::surface_encoder GTest::gtest_main)
  gtest_discover_tests(test_surface_encoder)
endif()

if(ZEBRA_POSE_BUILD_RENDERER)
  add_executable(test_renderer test_renderer.cpp)
  target_link_libraries(test_renderer PRIVATE zebra_pose::renderer GTest::gtest_main)
  gtest_discover_tests(test_renderer)
endif()
