#include <cstdio>
#include <fstream>
#include <string>

#include <gtest/gtest.h>

#include "zebra_pose/gt_renderer.hpp"
#include "zebra_pose/pinhole_camera.hpp"

namespace {

// A point in front of the camera must project to its pinhole pixel position.
TEST(PinholeCamera, ProjectsLikePinholeModel) {
  zebra_pose::PinholeCamera camera;
  camera.set_intrinsics(500.F, 520.F, 320.F, 240.F, 640.F, 480.F);
  const Eigen::Vector4f point(10.F, -5.F, 100.F, 1.F);
  const Eigen::Vector4f clip = camera.mvp(Eigen::Matrix4f::Identity()) * point;
  const float ndc_x = clip.x() / clip.w();
  const float ndc_y = clip.y() / clip.w();
  const float u = (ndc_x + 1.F) * 0.5F * 640.F;
  const float v = (1.F - (ndc_y + 1.F) * 0.5F) * 480.F;  // image rows go down
  EXPECT_NEAR(u, 500.F * 10.F / 100.F + 320.F, 1e-3);
  EXPECT_NEAR(v, 520.F * -5.F / 100.F + 240.F, 1e-3);
}

TEST(PinholeCamera, RejectsInvalidClipPlanes) {
  zebra_pose::PinholeCamera camera;
  EXPECT_THROW(camera.set_clip_planes(10.F, 5.F), std::invalid_argument);
  EXPECT_THROW(camera.set_clip_planes(0.F, 5.F), std::invalid_argument);
}

std::string write_colored_square(float half_size, int r, int g, int b) {
  const std::string path = testing::TempDir() + "zebra_pose_square.ply";
  std::ofstream f(path);
  f << "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
       "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 2\n"
       "property list uchar int vertex_indices\nend_header\n";
  const float s = half_size;
  f << -s << ' ' << -s << " 0 " << r << ' ' << g << ' ' << b << '\n';
  f << s << ' ' << -s << " 0 " << r << ' ' << g << ' ' << b << '\n';
  f << s << ' ' << s << " 0 " << r << ' ' << g << ' ' << b << '\n';
  f << -s << ' ' << s << " 0 " << r << ' ' << g << ' ' << b << '\n';
  f << "3 0 1 2\n3 0 2 3\n";
  return path;
}

class RendererTest : public testing::Test {
 protected:
  void SetUp() override {
    try {
      renderer_ = std::make_unique<zebra_pose::GtRenderer>(64, 48, 1);
    } catch (const std::exception& error) {
      GTEST_SKIP() << "no EGL/OpenGL available: " << error.what();
    }
    renderer_->set_intrinsics(50.F, 50.F, 32.F, 24.F);
    renderer_->bind_model(0, write_colored_square(10.F, 12, 34, 56), 1.F);
  }
  std::unique_ptr<zebra_pose::GtRenderer> renderer_;
};

TEST_F(RendererTest, CodeImageHasExactVertexColorsAndBlackBackground) {
  const auto image = renderer_->render_code_image(0, Eigen::Matrix3f::Identity(), Eigen::Vector3f(0, 0, 100));
  ASSERT_EQ(image.bgr.size(), 64U * 48U * 3U);
  const auto pixel = [&](int x, int y, int c) { return image.bgr[(static_cast<std::size_t>(y) * 64 + x) * 3 + c]; };
  // Square spans +-10 units at z=100 with f=50: +-5 px around the principal point.
  EXPECT_EQ(pixel(32, 24, 0), 56);  // B
  EXPECT_EQ(pixel(32, 24, 1), 34);  // G
  EXPECT_EQ(pixel(32, 24, 2), 12);  // R
  EXPECT_EQ(pixel(2, 2, 0) + pixel(2, 2, 1) + pixel(2, 2, 2), 0);
}

TEST_F(RendererTest, DepthIsLinearCameraZ) {
  const auto depth = renderer_->render_depth(0, Eigen::Matrix3f::Identity(), Eigen::Vector3f(0, 0, 100));
  EXPECT_NEAR(depth(24, 32), 100.F, 0.05F);
  EXPECT_EQ(depth(2, 2), 0.F);
}

TEST_F(RendererTest, ObjectsBeforeNearPlaneAreClipped) {
  // Default near plane is 30 units: a square at z = 20 must disappear ...
  auto depth = renderer_->render_depth(0, Eigen::Matrix3f::Identity(), Eigen::Vector3f(0, 0, 20));
  EXPECT_EQ(depth(24, 32), 0.F);
  // ... and be visible once the near plane is moved closer.
  renderer_->set_clip_planes(1.F, 250.F);
  depth = renderer_->render_depth(0, Eigen::Matrix3f::Identity(), Eigen::Vector3f(0, 0, 20));
  EXPECT_NEAR(depth(24, 32), 20.F, 0.01F);
}

}  // namespace
