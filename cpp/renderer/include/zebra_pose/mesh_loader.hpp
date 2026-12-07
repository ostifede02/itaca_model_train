// Mesh loading with assimp (refactored from render_related_source/model.hpp).
#pragma once

#include <string>
#include <vector>

#include <Eigen/Core>

namespace zebra_pose {

/// Vertex layout uploaded to OpenGL (position, RGBA colour, normal).
struct Vertex {
  Eigen::Vector3f position;
  Eigen::Vector4f color;
  Eigen::Vector3f normal;
};

/// One triangle mesh.
struct TriangleMesh {
  std::vector<Vertex> vertices;
  std::vector<unsigned int> indices;
};

/// Load every mesh of a model file (PLY/OBJ/...), triangulated, positions multiplied by
/// `scale`. Vertex colours come from the first colour set (missing colours -> grey 0.5,
/// missing normals -> (1, 1, 1)). Throws std::runtime_error if the file cannot be read.
std::vector<TriangleMesh> load_meshes(const std::string& path, float scale, float alpha = 1.0F);

}  // namespace zebra_pose
