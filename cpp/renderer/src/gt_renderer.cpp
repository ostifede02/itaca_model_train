#include "zebra_pose/gt_renderer.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>

#include "shader_program.hpp"
#include "zebra_pose/egl_context.hpp"
#include "zebra_pose/mesh_loader.hpp"

namespace zebra_pose {

GtRenderer::GtRenderer(int width, int height, int num_model_slots)
    : width_(width), height_(height), context_(std::make_unique<EglContext>()), slots_(num_model_slots) {
  if (width <= 0 || height <= 0 || num_model_slots <= 0) {
    throw std::invalid_argument("renderer: width, height and num_model_slots must be positive");
  }

  shader_ = std::make_unique<ShaderProgram>(kGroundTruthVertexShader, kGroundTruthFragmentShader);

  // Offscreen framebuffer: 8-bit RGBA colour + 24-bit depth, no multisampling
  // (the original used a GLFW window with GLFW_SAMPLES = 0 and the same formats).
  glGenFramebuffers(1, &framebuffer_);
  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
  glGenRenderbuffers(1, &color_buffer_);
  glBindRenderbuffer(GL_RENDERBUFFER, color_buffer_);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width_, height_);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color_buffer_);
  glGenRenderbuffers(1, &depth_buffer_);
  glBindRenderbuffer(GL_RENDERBUFFER, depth_buffer_);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width_, height_);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_buffer_);
  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("renderer: incomplete framebuffer");
  }
  glViewport(0, 0, width_, height_);

  camera_.set_intrinsics(1.0F, 1.0F, 0.5F * static_cast<float>(width_), 0.5F * static_cast<float>(height_),
                         static_cast<float>(width_), static_cast<float>(height_));
}

GtRenderer::~GtRenderer() {
  context_->make_current();
  for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
    release_slot(i);
  }
  shader_.reset();
  glDeleteRenderbuffers(1, &depth_buffer_);
  glDeleteRenderbuffers(1, &color_buffer_);
  glDeleteFramebuffers(1, &framebuffer_);
}

std::string GtRenderer::gl_description() const { return context_->description(); }

void GtRenderer::set_intrinsics(float fx, float fy, float cx, float cy) {
  camera_.set_intrinsics(fx, fy, cx, cy, static_cast<float>(width_), static_cast<float>(height_));
}

void GtRenderer::set_clip_planes(float near_plane, float far_plane) { camera_.set_clip_planes(near_plane, far_plane); }

void GtRenderer::check_slot(int model_id) const {
  if (model_id < 0 || model_id >= static_cast<int>(slots_.size())) {
    throw std::out_of_range("renderer: model slot " + std::to_string(model_id) + " does not exist");
  }
}

void GtRenderer::release_slot(int model_id) {
  for (GpuMesh& mesh : slots_[model_id]) {
    glDeleteVertexArrays(1, &mesh.vao);
    glDeleteBuffers(1, &mesh.vbo);
    glDeleteBuffers(1, &mesh.ebo);
  }
  slots_[model_id].clear();
}

void GtRenderer::bind_model(int model_id, const std::string& path, float scale) {
  check_slot(model_id);
  const std::vector<TriangleMesh> meshes = load_meshes(path, scale);
  context_->make_current();
  release_slot(model_id);

  for (const TriangleMesh& mesh : meshes) {
    GpuMesh gpu;
    glGenVertexArrays(1, &gpu.vao);
    glGenBuffers(1, &gpu.vbo);
    glGenBuffers(1, &gpu.ebo);

    glBindVertexArray(gpu.vao);
    glBindBuffer(GL_ARRAY_BUFFER, gpu.vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(mesh.vertices.size() * sizeof(Vertex)), mesh.vertices.data(),
                 GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gpu.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(mesh.indices.size() * sizeof(unsigned int)),
                 mesh.indices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, position)));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(offsetof(Vertex, color)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(offsetof(Vertex, normal)));
    glEnableVertexAttribArray(2);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    gpu.index_count = static_cast<int>(mesh.indices.size());
    slots_[model_id].push_back(gpu);
  }
}

void GtRenderer::draw(int model_id, const Eigen::Matrix3f& rotation, const Eigen::Vector3f& translation) {
  check_slot(model_id);
  if (slots_[model_id].empty()) {
    throw std::runtime_error("renderer: no model bound to slot " + std::to_string(model_id));
  }
  context_->make_current();
  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
  glViewport(0, 0, width_, height_);

  glClearDepth(1.0);
  glClearColor(0.0F, 0.0F, 0.0F, 1.0F);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LESS);

  Eigen::Matrix4f model_to_camera = Eigen::Matrix4f::Identity();
  model_to_camera.block<3, 3>(0, 0) = rotation;
  model_to_camera.block<3, 1>(0, 3) = translation;
  const Eigen::Matrix4f mvp = camera_.mvp(model_to_camera);

  shader_->use();
  const int location = shader_->uniform_location("K_Matrix");
  for (const GpuMesh& mesh : slots_[model_id]) {
    glBindVertexArray(mesh.vao);
    glUniformMatrix4fv(location, 1, GL_FALSE, mvp.data());  // Eigen is column-major, like OpenGL
    glDrawElements(GL_TRIANGLES, mesh.index_count, GL_UNSIGNED_INT, nullptr);
  }
  glBindVertexArray(0);
  glFinish();
}

ColorImage GtRenderer::render_code_image(int model_id, const Eigen::Matrix3f& rotation,
                                         const Eigen::Vector3f& translation) {
  draw(model_id, rotation, translation);

  ColorImage image;
  image.width = width_;
  image.height = height_;
  std::vector<unsigned char> bottom_up(static_cast<std::size_t>(width_) * height_ * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glPixelStorei(GL_PACK_ROW_LENGTH, 0);
  glReadPixels(0, 0, width_, height_, GL_BGR, GL_UNSIGNED_BYTE, bottom_up.data());

  // OpenGL rows start at the bottom; images start at the top.
  const std::size_t row = static_cast<std::size_t>(width_) * 3;
  image.bgr.resize(bottom_up.size());
  for (int y = 0; y < height_; ++y) {
    const auto* src = bottom_up.data() + static_cast<std::size_t>(height_ - 1 - y) * row;
    std::copy(src, src + row, image.bgr.data() + static_cast<std::size_t>(y) * row);
  }
  return image;
}

DepthImage GtRenderer::render_depth(int model_id, const Eigen::Matrix3f& rotation, const Eigen::Vector3f& translation) {
  draw(model_id, rotation, translation);

  DepthImage window_depth(height_, width_);
  glPixelStorei(GL_PACK_ALIGNMENT, 4);
  glPixelStorei(GL_PACK_ROW_LENGTH, 0);
  glReadPixels(0, 0, width_, height_, GL_DEPTH_COMPONENT, GL_FLOAT, window_depth.data());

  // Window depth -> linear camera depth, same formula as the original; background -> 0.
  const float near_z = camera_.near_plane();
  const float far_z = camera_.far_plane();
  DepthImage z(height_, width_);
  for (int i = 0; i < height_; ++i) {
    for (int j = 0; j < width_; ++j) {
      const float d = window_depth(i, j);
      if (d == 1.F) {
        z(height_ - i - 1, j) = 0.F;
        continue;
      }
      const float clip_z = (d - 0.5F) * 2.0F;
      z(height_ - i - 1, j) = 2 * far_z * near_z / ((far_z + near_z) - clip_z * (far_z - near_z));
    }
  }
  return z;
}

}  // namespace zebra_pose
