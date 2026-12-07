#include <cmath>
#include <set>

#include <gtest/gtest.h>

#include <pcl/PolygonMesh.h>
#include <pcl/conversions.h>

#include "zebra_pose/surface_encoder.hpp"

namespace {

// Regular grid of n x n vertices on the plane z = 0, split into triangles.
void make_grid(int n, pcl::PolygonMesh& mesh, pcl::PointCloud<pcl::PointXYZ>& points) {
  points.clear();
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      points.push_back(pcl::PointXYZ(static_cast<float>(x), static_cast<float>(y), 0.0F));
    }
  }
  mesh.polygons.clear();
  for (int y = 0; y + 1 < n; ++y) {
    for (int x = 0; x + 1 < n; ++x) {
      const pcl::index_t i = y * n + x;
      pcl::Vertices a;
      a.vertices = {i, i + 1, i + n};
      pcl::Vertices b;
      b.vertices = {i + 1, i + n + 1, i + n};
      mesh.polygons.push_back(a);
      mesh.polygons.push_back(b);
    }
  }
  pcl::toPCLPointCloud2(points, mesh.cloud);
}

}  // namespace

TEST(SurfaceEncoder, ClassIdToRgbSplitsBytes) {
  const auto rgb = zebra_pose::class_id_to_rgb(0x0A0B0C);
  EXPECT_EQ(rgb[0], 0x0C);
  EXPECT_EQ(rgb[1], 0x0B);
  EXPECT_EQ(rgb[2], 0x0A);
}

TEST(SurfaceEncoder, SplitIsBalanced) {
  pcl::PolygonMesh mesh;
  pcl::PointCloud<pcl::PointXYZ> points;
  make_grid(9, mesh, points);  // 81 points
  zebra_pose::PointIndices all(points.size());
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i] = static_cast<int>(i);
  }
  const auto split = zebra_pose::split_balanced(points, all, 2, false);
  ASSERT_EQ(split.size(), 2U);
  EXPECT_EQ(split[0].size() + split[1].size(), 81U);
  EXPECT_LE(split[0].size(), 41U);
  EXPECT_LE(split[1].size(), 41U);
}

TEST(SurfaceEncoder, EncodingCoversAllClasses) {
  pcl::PolygonMesh mesh;
  pcl::PointCloud<pcl::PointXYZ> points;
  make_grid(32, mesh, points);  // 1024 points -> up to 2^10 classes
  zebra_pose::EncoderOptions options;
  options.levels = 6;
  const auto encoding = zebra_pose::encode_surface(mesh, points, options);
  EXPECT_EQ(encoding.num_classes, 64);
  ASSERT_EQ(encoding.vertex_class.size(), points.size());
  std::set<int> used(encoding.vertex_class.begin(), encoding.vertex_class.end());
  EXPECT_EQ(used.size(), 64U);  // balanced splits: every class gets vertices
  EXPECT_EQ(*used.begin(), 0);
  EXPECT_EQ(*used.rbegin(), 63);
  for (const auto& p : encoding.class_points) {
    if (!std::isnan(p[0])) {
      EXPECT_NEAR(p[2], 0.0, 1e-9);  // class points lie on the surface plane
    }
  }
}

TEST(SurfaceEncoder, TooFewPointsThrows) {
  pcl::PolygonMesh mesh;
  pcl::PointCloud<pcl::PointXYZ> points;
  make_grid(4, mesh, points);  // 16 points < 2^5 leaves
  zebra_pose::EncoderOptions options;
  options.levels = 5;
  EXPECT_THROW(zebra_pose::encode_surface(mesh, points, options), std::runtime_error);
}

TEST(SurfaceEncoder, ColoredMeshDuplicatesSharedVertices) {
  pcl::PolygonMesh mesh;
  pcl::PointCloud<pcl::PointXYZ> points;
  make_grid(3, mesh, points);
  const std::vector<int> face_class(mesh.polygons.size(), 5);
  const pcl::PolygonMesh colored = zebra_pose::make_class_colored_mesh(mesh, points, face_class);
  pcl::PointCloud<pcl::PointXYZRGB> cloud;
  pcl::fromPCLPointCloud2(colored.cloud, cloud);
  // All grid vertices are used, so every face corner ends up with its own vertex.
  EXPECT_EQ(cloud.size(), 3 * mesh.polygons.size());
  std::set<pcl::index_t> seen;
  for (const auto& polygon : colored.polygons) {
    for (const auto v : polygon.vertices) {
      EXPECT_TRUE(seen.insert(v).second) << "vertex shared between faces";
      EXPECT_EQ(cloud[v].r, 5);
    }
  }
}
