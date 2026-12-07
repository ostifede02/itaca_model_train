#include "zebra_pose/mesh_loader.hpp"

#include <stdexcept>

#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <assimp/Importer.hpp>

namespace zebra_pose {
namespace {

TriangleMesh convert_mesh(const aiMesh& mesh, float scale, float alpha) {
  TriangleMesh out;
  out.vertices.reserve(mesh.mNumVertices);
  for (unsigned int i = 0; i < mesh.mNumVertices; ++i) {
    Vertex v;
    v.position = Eigen::Vector3f(mesh.mVertices[i].x * scale, mesh.mVertices[i].y * scale, mesh.mVertices[i].z * scale);
    if (mesh.mColors[0] != nullptr) {
      v.color = Eigen::Vector4f(mesh.mColors[0][i].r, mesh.mColors[0][i].g, mesh.mColors[0][i].b, alpha);
    } else {
      // The original left the colour uninitialised in this case; grey is what it intended.
      v.color = Eigen::Vector4f(0.5F, 0.5F, 0.5F, alpha);
    }
    if (mesh.mNormals != nullptr) {
      v.normal = Eigen::Vector3f(mesh.mNormals[i].x, mesh.mNormals[i].y, mesh.mNormals[i].z);
    } else {
      v.normal = Eigen::Vector3f(1.0F, 1.0F, 1.0F);
    }
    out.vertices.push_back(v);
  }
  for (unsigned int f = 0; f < mesh.mNumFaces; ++f) {
    const aiFace& face = mesh.mFaces[f];
    for (unsigned int k = 0; k < face.mNumIndices; ++k) {
      out.indices.push_back(face.mIndices[k]);
    }
  }
  return out;
}

void collect(const aiNode& node, const aiScene& scene, float scale, float alpha, std::vector<TriangleMesh>& out) {
  for (unsigned int i = 0; i < node.mNumMeshes; ++i) {
    out.push_back(convert_mesh(*scene.mMeshes[node.mMeshes[i]], scale, alpha));
  }
  for (unsigned int i = 0; i < node.mNumChildren; ++i) {
    collect(*node.mChildren[i], scene, scale, alpha, out);
  }
}

}  // namespace

std::vector<TriangleMesh> load_meshes(const std::string& path, float scale, float alpha) {
  Assimp::Importer importer;
  const aiScene* scene = importer.ReadFile(path, aiProcess_Triangulate);
  if (scene == nullptr || (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) != 0 || scene->mRootNode == nullptr) {
    throw std::runtime_error("cannot load mesh " + path + ": " + importer.GetErrorString());
  }
  std::vector<TriangleMesh> meshes;
  collect(*scene->mRootNode, *scene, scale, alpha, meshes);
  return meshes;
}

}  // namespace zebra_pose
