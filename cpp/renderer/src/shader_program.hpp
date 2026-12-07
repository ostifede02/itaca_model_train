// GLSL program built from in-memory sources (replaces render_related_source/shader.hpp,
// which loaded the shaders from a hard-coded absolute path).
#pragma once

namespace zebra_pose {

class ShaderProgram {
 public:
  ShaderProgram(const char* vertex_source, const char* fragment_source);
  ~ShaderProgram();
  ShaderProgram(const ShaderProgram&) = delete;
  ShaderProgram& operator=(const ShaderProgram&) = delete;

  void use() const;
  int uniform_location(const char* name) const;

 private:
  unsigned int id_ = 0;
};

/// Shaders of the ground-truth renderer: position transformed by one 4x4 matrix,
/// colour passed through unchanged. Identical to shader_groundtruth.{vs,fs} except
/// for "#version 330 core" (was 460 core; the context is 3.3 and Mesa's CPU renderer
/// may not expose 4.6).
extern const char* const kGroundTruthVertexShader;
extern const char* const kGroundTruthFragmentShader;

}  // namespace zebra_pose
