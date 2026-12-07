# Headless OpenGL renderer (replaces Render_GT_Color_Mesh_to_GT_Img)
find_package(OpenGL REQUIRED COMPONENTS OpenGL EGL)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(assimp REQUIRED)

add_library(
  zebra_pose_renderer STATIC
  src/egl_context.cpp
  src/gt_renderer.cpp
  src/mesh_loader.cpp
  src/pinhole_camera.cpp
  src/shader_program.cpp)
add_library(zebra_pose::renderer ALIAS zebra_pose_renderer)
target_include_directories(
  zebra_pose_renderer
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(
  zebra_pose_renderer
  PUBLIC Eigen3::Eigen
  PRIVATE OpenGL::OpenGL OpenGL::EGL assimp::assimp zebra_pose_warnings)
