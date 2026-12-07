// Offscreen renderer for zebra_pose ground truth (refactored from render_related_source/
// opengl_render.{hpp,cpp} and the Python C-API module RenderModule.cpp).
//
// - render_code_image(): draws a class-coloured mesh (vertex colours, no lighting,
//   no anti-aliasing) and returns the image as the original wrote it to PNG
//   (BGR, top row first).
// - render_depth(): draws a mesh and returns the linear camera-space depth per pixel
//   (0 where the object is not visible), used by the ICP refinement.
//
// Units are those of the bound mesh after `scale` (zebra_pose uses 0.1, i.e. cm), and
// translations and clip planes must be given in the same units.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "zebra_pose/pinhole_camera.hpp"

namespace zebra_pose {

class EglContext;
class ShaderProgram;

/// Row-major float image (height x width).
using DepthImage = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// 8-bit, 3-channel image in BGR order, row-major (height x width x 3).
struct ColorImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> bgr;
};

class GtRenderer {
 public:
  /// Creates the OpenGL context and an offscreen framebuffer of the given size.
  /// `num_model_slots` models can be bound at the same time.
  GtRenderer(int width, int height, int num_model_slots = 1);
  ~GtRenderer();
  GtRenderer(const GtRenderer&) = delete;
  GtRenderer& operator=(const GtRenderer&) = delete;

  int width() const { return width_; }
  int height() const { return height_; }
  std::string gl_description() const;

  /// Pinhole intrinsics (pixels) for the next renders.
  void set_intrinsics(float fx, float fy, float cx, float cy);
  /// Clip planes in renderer units (defaults: 30 / 250, as in the original).
  void set_clip_planes(float near_plane, float far_plane);
  const PinholeCamera& camera() const { return camera_; }

  /// Load a mesh into slot `model_id`, positions multiplied by `scale`.
  void bind_model(int model_id, const std::string& path, float scale);

  /// Render the coloured mesh in slot `model_id` at pose (R, t) (model -> camera).
  ColorImage render_code_image(int model_id, const Eigen::Matrix3f& rotation, const Eigen::Vector3f& translation);

  /// Render the linear depth of the mesh in slot `model_id` at pose (R, t).
  DepthImage render_depth(int model_id, const Eigen::Matrix3f& rotation, const Eigen::Vector3f& translation);

 private:
  struct GpuMesh {
    unsigned int vao = 0;
    unsigned int vbo = 0;
    unsigned int ebo = 0;
    int index_count = 0;
  };

  void check_slot(int model_id) const;
  void release_slot(int model_id);
  void draw(int model_id, const Eigen::Matrix3f& rotation, const Eigen::Vector3f& translation);

  int width_;
  int height_;
  std::unique_ptr<EglContext> context_;
  std::unique_ptr<ShaderProgram> shader_;
  unsigned int framebuffer_ = 0;
  unsigned int color_buffer_ = 0;
  unsigned int depth_buffer_ = 0;
  PinholeCamera camera_;
  std::vector<std::vector<GpuMesh>> slots_;
};

}  // namespace zebra_pose
