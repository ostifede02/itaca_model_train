#include "zebra_pose/surface_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include <pcl/conversions.h>
#include <pcl/io/obj_io.h>
#include <pcl/io/ply_io.h>

#include <opencv2/core.hpp>

namespace zebra_pose {
namespace {

GroupSplit to_global_indices(const GroupSplit& local, const PointIndices& parent) {
  GroupSplit global(local.size());
  for (std::size_t g = 0; g < local.size(); ++g) {
    global[g].resize(local[g].size());
    for (std::size_t j = 0; j < local[g].size(); ++j) {
      global[g][j] = parent[local[g][j]];
    }
  }
  return global;
}

// Keep the `target` points of `group` that are farthest from `other_center`; move the
// rest to `other_group`. Only the first `count` entries of `group` are considered.
//
// Quirk kept from the original: the squared distances (double) are stored in a
// std::pair<int, int>, i.e. truncated to int before sorting. Ties are broken by the
// larger local index (std::greater on the pair).
void rebalance(PointIndices& group, PointIndices& other_group, std::size_t count, std::size_t target,
               const std::vector<std::vector<double>>& distances, std::size_t other_center) {
  std::vector<std::pair<int, int>> order;
  order.reserve(count);
  for (std::size_t j = 0; j < count; ++j) {
    order.emplace_back(static_cast<int>(distances[group[j]][other_center]), static_cast<int>(j));
  }
  std::sort(order.begin(), order.end(), std::greater<std::pair<int, int>>());

  PointIndices kept(target);
  for (std::size_t j = 0; j < count; ++j) {
    const int point = group[order[j].second];
    if (j < target) {
      kept[j] = point;
    } else {
      other_group.push_back(point);
    }
  }
  group = std::move(kept);
}

}  // namespace

GroupSplit split_balanced(const pcl::PointCloud<pcl::PointXYZ>& points, const PointIndices& indices, int num_groups,
                          bool verbose) {
  const int num_points = static_cast<int>(indices.size());
  if (num_points < num_groups) {
    throw std::runtime_error("surface encoder: a group has fewer points (" + std::to_string(num_points) +
                             ") than divisions (" + std::to_string(num_groups) +
                             "); up-sample the mesh to at least divisions^levels vertices");
  }

  cv::Mat samples(num_points, 1, CV_32FC3);
  for (int i = 0; i < num_points; ++i) {
    const pcl::PointXYZ& p = points.points[indices[i]];
    float* row = samples.ptr<float>(i);
    row[0] = p.x;
    row[1] = p.y;
    row[2] = p.z;
  }

  cv::Mat labels;
  std::vector<cv::Point3f> centers;
  cv::kmeans(samples, num_groups, labels, cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 10, 1.0), 3,
             cv::KMEANS_PP_CENTERS, centers);
  if (static_cast<int>(centers.size()) != num_groups) {
    // The original printed a message and silently reused stale output here.
    throw std::runtime_error("surface encoder: k-means returned an unexpected number of centers");
  }
  if (verbose) {
    std::cout << "points in group: " << num_points << ", centers: " << centers.size() << '\n';
  }

  // Assign every point to its nearest center (labels from k-means are not used,
  // exactly like the original).
  GroupSplit local(num_groups);
  std::vector<std::vector<double>> distances(num_points);
  for (int i = 0; i < num_points; ++i) {
    const pcl::PointXYZ& p = points.points[indices[i]];
    std::vector<double> d(num_groups);
    for (int c = 0; c < num_groups; ++c) {
      const double dx = centers[c].x - p.x;
      const double dy = centers[c].y - p.y;
      const double dz = centers[c].z - p.z;
      d[c] = dx * dx + dy * dy + dz * dz;
    }
    const auto nearest = static_cast<int>(std::distance(d.begin(), std::min_element(d.begin(), d.end())));
    local[nearest].push_back(i);
    distances[i] = std::move(d);
  }

  // Balance groups 0 and 1 to num_points / 2 points each. Only groups 0 and 1 are
  // balanced, so divisions_per_level > 2 is not fully supported (as in the original).
  const std::size_t target = static_cast<std::size_t>(num_points / 2);
  const std::size_t count0 = local[0].size();
  const std::size_t count1 = local[1].size();
  if (count0 > target) {
    rebalance(local[0], local[1], count0, target, distances, 1);
  }
  if (count1 > target) {
    rebalance(local[1], local[0], count1, target, distances, 0);
  }

  return to_global_indices(local, indices);
}

Hierarchy build_hierarchy(const pcl::PointCloud<pcl::PointXYZ>& points, const EncoderOptions& options) {
  PointIndices all(points.points.size());
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i] = static_cast<int>(i);
  }

  Hierarchy hierarchy(options.levels + 1);
  hierarchy[0] = HierarchyLevel{GroupSplit{all}};

  for (int level = 0; level < options.levels; ++level) {
    if (options.verbose) {
      std::cout << "level " << level << '\n';
    }
    const HierarchyLevel& parents = hierarchy[level];
    HierarchyLevel& children = hierarchy[level + 1];
    for (std::size_t j = 0; j < parents.size(); ++j) {
      const std::size_t groups_per_split = parents[j].size();
      children.resize(parents.size() * groups_per_split);
      for (std::size_t k = 0; k < groups_per_split; ++k) {
        children[j * groups_per_split + k] =
            split_balanced(points, parents[j][k], options.divisions_per_level, options.verbose);
      }
    }
  }
  return hierarchy;
}

std::vector<int> vertex_classes_from_hierarchy(const Hierarchy& hierarchy, std::size_t num_points) {
  // Base-2 composition, the coarsest level is the most significant bit. Like the
  // original, only groups 0 and 1 of every split contribute.
  std::vector<int> vertex_class(num_points, 0);
  const int num_levels = static_cast<int>(hierarchy.size());
  for (int level = 1; level < num_levels; ++level) {
    const int bit_value = 1 << (num_levels - level - 1);
    for (const GroupSplit& split : hierarchy[level]) {
      for (int m = 0; m < 2; ++m) {
        for (const int point : split[m]) {
          vertex_class[point] += m * bit_value;
        }
      }
    }
  }
  return vertex_class;
}

std::vector<int> face_classes_from_vertices(const std::vector<int>& vertex_class, const pcl::PolygonMesh& mesh) {
  std::vector<int> face_class(mesh.polygons.size());
  for (std::size_t f = 0; f < mesh.polygons.size(); ++f) {
    const auto& v = mesh.polygons[f].vertices;
    const int c0 = vertex_class[v[0]];
    const int c1 = vertex_class[v[1]];
    const int c2 = vertex_class[v[2]];
    if (c0 == c1 || c0 == c2) {
      face_class[f] = c0;
    } else if (c1 == c2) {
      face_class[f] = c1;
    } else {
      face_class[f] = c0;
    }
  }
  return face_class;
}

std::vector<std::array<double, 3>> class_points_from_faces(int num_classes, const std::vector<int>& face_class,
                                                           const pcl::PolygonMesh& mesh,
                                                           const pcl::PointCloud<pcl::PointXYZ>& points) {
  std::vector<std::vector<int>> faces_of_class(num_classes);
  for (std::size_t f = 0; f < face_class.size(); ++f) {
    faces_of_class[face_class[f]].push_back(static_cast<int>(f));
  }

  std::vector<std::array<double, 3>> class_points(num_classes);
  for (int c = 0; c < num_classes; ++c) {
    // Every face contributes its three vertices (shared vertices are counted again).
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_z = 0.0;
    int count = 0;
    for (const int f : faces_of_class[c]) {
      for (int k = 0; k < 3; ++k) {
        const pcl::PointXYZ& p = points.points[mesh.polygons[f].vertices[k]];
        sum_x += p.x;
        sum_y += p.y;
        sum_z += p.z;
        ++count;
      }
    }
    // A class without faces yields 0/0 = NaN, as in the original.
    class_points[c] = {sum_x / count, sum_y / count, sum_z / count};
  }
  return class_points;
}

SurfaceEncoding encode_surface(const pcl::PolygonMesh& mesh, const pcl::PointCloud<pcl::PointXYZ>& points,
                               const EncoderOptions& options) {
  if (options.divisions_per_level < 2 || options.levels < 1) {
    throw std::invalid_argument("surface encoder: divisions_per_level must be >= 2 and levels >= 1");
  }
  SurfaceEncoding encoding;
  encoding.divisions_per_level = options.divisions_per_level;
  encoding.levels = options.levels;
  encoding.num_classes = static_cast<int>(std::pow(options.divisions_per_level, options.levels));

  const Hierarchy hierarchy = build_hierarchy(points, options);
  encoding.vertex_class = vertex_classes_from_hierarchy(hierarchy, points.points.size());
  encoding.face_class = face_classes_from_vertices(encoding.vertex_class, mesh);
  encoding.class_points = class_points_from_faces(encoding.num_classes, encoding.face_class, mesh, points);
  return encoding;
}

std::array<std::uint8_t, 3> class_id_to_rgb(int class_id) {
  return {static_cast<std::uint8_t>(class_id & 0x0000FF), static_cast<std::uint8_t>((class_id & 0x00FF00) >> 8),
          static_cast<std::uint8_t>((class_id & 0xFF0000) >> 16)};
}

pcl::PolygonMesh make_class_colored_mesh(const pcl::PolygonMesh& mesh, const pcl::PointCloud<pcl::PointXYZ>& points,
                                         const std::vector<int>& face_class) {
  pcl::PolygonMesh out;
  out.polygons.resize(mesh.polygons.size());

  // Unused vertices stay at the origin with colour 0, as in the original.
  pcl::PointCloud<pcl::PointXYZRGB> colored;
  colored.resize(points.points.size());

  std::unordered_set<int> used;
  for (std::size_t f = 0; f < mesh.polygons.size(); ++f) {
    out.polygons[f].vertices.resize(3);
    const auto rgb = class_id_to_rgb(face_class[f]);
    for (int k = 0; k < 3; ++k) {
      const int vertex = static_cast<int>(mesh.polygons[f].vertices[k]);
      pcl::PointXYZRGB p;
      p.x = points.points[vertex].x;
      p.y = points.points[vertex].y;
      p.z = points.points[vertex].z;
      p.r = rgb[0];
      p.g = rgb[1];
      p.b = rgb[2];
      if (used.find(vertex) == used.end()) {
        used.insert(vertex);
        out.polygons[f].vertices[k] = vertex;
        colored.points[vertex] = p;
      } else {
        // Vertex already coloured by another face: duplicate it.
        colored.push_back(p);
        const int duplicate = static_cast<int>(colored.points.size()) - 1;
        used.insert(duplicate);
        out.polygons[f].vertices[k] = duplicate;
      }
    }
  }
  pcl::toPCLPointCloud2(colored, out.cloud);
  return out;
}

void write_correspondence_table(const std::string& path, const SurfaceEncoding& encoding) {
  std::ofstream file(path);
  if (!file) {
    throw std::runtime_error("cannot write " + path);
  }
  // Default stream formatting (6 significant digits), identical to the original files.
  file << encoding.num_classes << ' ' << encoding.divisions_per_level << ' ' << encoding.levels << '\n';
  for (std::size_t c = 0; c < encoding.class_points.size(); ++c) {
    const auto& p = encoding.class_points[c];
    file << c << ' ' << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
  }
}

SurfaceEncoding encode_mesh_file(const std::string& obj_path, const std::string& table_path,
                                 const std::string& colored_ply_path, const EncoderOptions& options) {
  pcl::PolygonMesh mesh;
  pcl::PointCloud<pcl::PointXYZ> points;
  if (pcl::io::loadOBJFile(obj_path, mesh) != 0 || pcl::io::loadOBJFile(obj_path, points) != 0) {
    throw std::runtime_error("cannot read mesh " + obj_path);
  }
  for (const auto& polygon : mesh.polygons) {
    if (polygon.vertices.size() != 3) {
      throw std::runtime_error("mesh " + obj_path + " must be triangulated");
    }
  }

  SurfaceEncoding encoding = encode_surface(mesh, points, options);
  write_correspondence_table(table_path, encoding);

  const pcl::PolygonMesh colored = make_class_colored_mesh(mesh, points, encoding.face_class);
  if (pcl::io::savePLYFile(colored_ply_path, colored) != 0) {  // ASCII, as in the original
    throw std::runtime_error("cannot write " + colored_ply_path);
  }
  return encoding;
}

}  // namespace zebra_pose
