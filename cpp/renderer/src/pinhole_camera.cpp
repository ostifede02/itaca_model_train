#include "zebra_pose/pinhole_camera.hpp"

#include <stdexcept>

namespace zebra_pose {

PinholeCamera::PinholeCamera() {
  look_at(Eigen::Vector3f(0, 0, 0), Eigen::Vector3f(0, 0, 1), Eigen::Vector3f(0, -1, 0));
}

void PinholeCamera::set_intrinsics(float fx, float fy, float cx, float cy, float width, float height) {
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
  width_ = width;
  height_ = height;
  update_projection();
}

void PinholeCamera::set_clip_planes(float near_plane, float far_plane) {
  if (!(near_plane > 0.0F && far_plane > near_plane)) {
    throw std::invalid_argument("clip planes must satisfy 0 < near < far");
  }
  near_ = near_plane;
  far_ = far_plane;
  update_projection();
}

Eigen::Matrix4f PinholeCamera::mvp(const Eigen::Matrix4f& model_to_camera) const {
  return projection_ * view_ * model_to_camera;
}

void PinholeCamera::update_projection() {
  // Same expressions (and float/double mix) as the original.
  const float near_f = near_;
  const float far_f = far_;
  const float gl_cy = height_ - cy_;
  const float left = (-cx_ * near_f) / fx_;
  const float right = ((width_ - cx_) * near_f) / fx_;
  const float bottom = -(gl_cy * near_f) / fy_;
  const float top = ((height_ - gl_cy) * near_f) / fy_;

  projection_.setZero();
  projection_(0, 0) = 2. * near_f / (right - left);
  projection_(1, 1) = 2. * near_f / (top - bottom);
  projection_(0, 2) = (right + left) / (right - left);
  projection_(1, 2) = (top + bottom) / (top - bottom);
  projection_(2, 2) = -(far_f + near_f) / (far_f - near_f);
  projection_(3, 2) = -1.0;
  projection_(2, 3) = -2. * near_f * far_f / (far_f - near_f);
}

void PinholeCamera::look_at(const Eigen::Vector3f& eye, const Eigen::Vector3f& center, const Eigen::Vector3f& up) {
  const Eigen::Vector3f f = (center - eye).normalized();
  Eigen::Vector3f u = up.normalized();
  const Eigen::Vector3f s = f.cross(u).normalized();
  u = s.cross(f);

  view_ = Eigen::Matrix4f::Identity();
  view_(0, 0) = s.x();
  view_(0, 1) = s.y();
  view_(0, 2) = s.z();
  view_(0, 3) = -s.dot(eye);
  view_(1, 0) = u.x();
  view_(1, 1) = u.y();
  view_(1, 2) = u.z();
  view_(1, 3) = -u.dot(eye);
  view_(2, 0) = -f.x();
  view_(2, 1) = -f.y();
  view_(2, 2) = -f.z();
  view_(2, 3) = f.dot(eye);
}

}  // namespace zebra_pose
