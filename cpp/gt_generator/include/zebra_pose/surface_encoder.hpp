// Hierarchical surface encoding of a mesh (method of Su et al., "ZebraPose", CVPR 2022).
//
// The vertices of a mesh are split recursively into `divisions_per_level` groups
// (balanced k-means, OpenCV) for `levels` levels. Every vertex gets a class id whose
// base-2 digits are the group indices along that hierarchy, so the most significant
// bit is the coarsest split. Faces and the class -> 3D point table are derived from
// the vertex classes.
//
// This is a refactoring of Binary_Code_GT_Generator/Generate_Mesh_with_GT_Color.cpp.
// The numerical behaviour is intentionally identical to the original, including its
// quirks (documented inline), so that generated encodings match the published ones.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <pcl/PolygonMesh.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace zebra_pose {

/// Indices of points that belong to one group.
using PointIndices = std::vector<int>;
/// The groups produced by splitting one parent group.
using GroupSplit = std::vector<PointIndices>;
/// All splits of one hierarchy level.
using HierarchyLevel = std::vector<GroupSplit>;
/// Level 0 holds the single root group; level i+1 holds the splits of level i.
using Hierarchy = std::vector<HierarchyLevel>;

/// Result of encoding a mesh.
struct SurfaceEncoding {
  int divisions_per_level = 2;
  int levels = 16;
  int num_classes = 0;                              ///< divisions_per_level ^ levels
  std::vector<int> vertex_class;                    ///< class id per input vertex
  std::vector<int> face_class;                      ///< class id per face
  std::vector<std::array<double, 3>> class_points;  ///< 3D point per class (NaN if the class has no face)
};

/// Options for encode_surface().
struct EncoderOptions {
  int divisions_per_level = 2;  ///< only 2 is fully supported (see README / ANALYSIS.md)
  int levels = 16;
  bool verbose = false;  ///< print the per-split progress like the original tool
};

/// Split `points[indices]` into `num_groups` groups with balanced k-means.
/// Returns the groups as indices into `points`.
GroupSplit split_balanced(const pcl::PointCloud<pcl::PointXYZ>& points, const PointIndices& indices, int num_groups,
                          bool verbose);

/// Build the full split hierarchy of the vertices.
Hierarchy build_hierarchy(const pcl::PointCloud<pcl::PointXYZ>& points, const EncoderOptions& options);

/// Class id per vertex from the hierarchy.
std::vector<int> vertex_classes_from_hierarchy(const Hierarchy& hierarchy, std::size_t num_points);

/// Class id per face (majority of its three vertices, ties -> first vertex).
std::vector<int> face_classes_from_vertices(const std::vector<int>& vertex_class, const pcl::PolygonMesh& mesh);

/// 3D point per class: mean of the vertices of all faces in the class.
std::vector<std::array<double, 3>> class_points_from_faces(int num_classes, const std::vector<int>& face_class,
                                                           const pcl::PolygonMesh& mesh,
                                                           const pcl::PointCloud<pcl::PointXYZ>& points);

/// Run the whole encoding on a mesh.
SurfaceEncoding encode_surface(const pcl::PolygonMesh& mesh, const pcl::PointCloud<pcl::PointXYZ>& points,
                               const EncoderOptions& options);

/// Colour that encodes a class id: R = bits 0-7, G = bits 8-15, B = bits 16-23.
std::array<std::uint8_t, 3> class_id_to_rgb(int class_id);

/// Mesh whose faces are flat-coloured with their class colour (vertices are
/// duplicated where needed so that each face has its own coloured vertices).
pcl::PolygonMesh make_class_colored_mesh(const pcl::PolygonMesh& mesh, const pcl::PointCloud<pcl::PointXYZ>& points,
                                         const std::vector<int>& face_class);

/// Write the class -> 3D point table ("Class_CorresPoint" text format).
void write_correspondence_table(const std::string& path, const SurfaceEncoding& encoding);

/// Load an OBJ mesh, encode it and write the table and the coloured PLY mesh.
/// Equivalent to the original Generate_Mesh_with_GT_Color executable.
SurfaceEncoding encode_mesh_file(const std::string& obj_path, const std::string& table_path,
                                 const std::string& colored_ply_path, const EncoderOptions& options);

}  // namespace zebra_pose
