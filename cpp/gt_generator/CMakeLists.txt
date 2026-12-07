# Surface encoder: library + command-line tool (replaces Generate_Mesh_with_GT_Color)
find_package(PCL REQUIRED COMPONENTS common io)
find_package(OpenCV REQUIRED COMPONENTS core)

add_library(zebra_pose_surface_encoder STATIC src/surface_encoder.cpp)
add_library(zebra_pose::surface_encoder ALIAS zebra_pose_surface_encoder)
target_include_directories(zebra_pose_surface_encoder PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(zebra_pose_surface_encoder SYSTEM PUBLIC ${PCL_INCLUDE_DIRS})
target_compile_definitions(zebra_pose_surface_encoder PUBLIC ${PCL_DEFINITIONS})
target_link_libraries(
  zebra_pose_surface_encoder
  PUBLIC ${PCL_COMMON_LIBRARIES} ${PCL_IO_LIBRARIES} opencv_core
  PRIVATE zebra_pose_warnings)

add_executable(zebra_pose_encode_mesh apps/encode_mesh_main.cpp)
target_link_libraries(zebra_pose_encode_mesh PRIVATE zebra_pose::surface_encoder zebra_pose_warnings)
if(SKBUILD)
  # Let the installed executable find the conda/system libraries it was built against.
  set_target_properties(zebra_pose_encode_mesh PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
endif()
install(TARGETS zebra_pose_encode_mesh RUNTIME DESTINATION "${ZEBRA_POSE_BIN_INSTALL_DIR}")
