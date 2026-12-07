// OpenGL projection for a pinhole camera (refactored from render_related_source/camera.hpp).
//
// Computes exactly the same matrices as the original (float arithmetic, OpenGL
// look-at with the camera looking down +z and y pointing down). The near/far clip
// planes are parameters; the defaults are the original hard-coded values, expressed
// in renderer units (zebra_pose renders with model scale 0.1, i.e. centimetres, so the
// defaults correspond to 0.3 m .. 2.5 m).
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace zebra_pose {

class PinholeCamera {
 public:
  static constexpr float kDefaultNear = 30.0F;
  static constexpr float kDefaultFar = 250.0F;

  PinholeCamera();

  /// Intrinsics in pixels and the image size the projection maps to.
  void set_intrinsics(float fx, float fy, float cx, float cy, float width, float height);

  /// Near/far clip planes (renderer units). Requires 0 < near < far.
  void set_clip_planes(float near_plane, float far_plane);

  float near_plane() const { return near_; }
  float far_plane() const { return far_; }

  /// projection * view * model_to_camera
  Eigen::Matrix4f mvp(const Eigen::Matrix4f& model_to_camera) const;

  const Eigen::Matrix4f& projection() const { return projection_; }
  const Eigen::Matrix4f& view() const { return view_; }

 private:
  void update_projection();
  void look_at(const Eigen::Vector3f& eye, const Eigen::Vector3f& center, const Eigen::Vector3f& up);

  float fx_ = 1.0F;
  float fy_ = 1.0F;
  float cx_ = 0.0F;
  float cy_ = 0.0F;
  float width_ = 1.0F;
  float height_ = 1.0F;
  float near_ = kDefaultNear;
  float far_ = kDefaultFar;
  Eigen::Matrix4f projection_ = Eigen::Matrix4f::Zero();
  Eigen::Matrix4f view_ = Eigen::Matrix4f::Identity();
};

}  // namespace zebra_pose
