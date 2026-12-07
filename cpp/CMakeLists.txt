# Warnings for our own C++ code (third-party code keeps its own flags).
add_library(zebra_pose_warnings INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(zebra_pose_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_subdirectory(third_party)

if(ZEBRA_POSE_BUILD_GT_ENCODER)
  add_subdirectory(gt_generator)
endif()

if(ZEBRA_POSE_BUILD_RENDERER)
  add_subdirectory(renderer)
endif()

if(ZEBRA_POSE_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()

if(ZEBRA_POSE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
