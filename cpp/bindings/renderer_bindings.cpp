// Python module itaca_model_train.models.zebra_pose._renderer (replaces the CPython C-API module "Render").
//
// Old API (global state)                 New API (one object per renderer)
//   Render.init(params, n)          ->   Renderer(width, height, num_model_slots=n) + set_intrinsics
//   Render.reset_camera_params(p)   ->   Renderer.set_intrinsics(fx, fy, cx, cy)
//   Render.bind_3D_model(path,i,s)  ->   Renderer.bind_model(i, path, s)
//   Render.render_GT_visible_side   ->   Renderer.render_code_image(i, R, t) (returns the BGR image)
//   Render.get_object_surface_depth ->   Renderer.render_depth(i, R, t)
//   Render.delete()                 ->   garbage collection / Renderer.close()
#include <memory>
#include <stdexcept>

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "zebra_pose/gt_renderer.hpp"

namespace py = pybind11;

namespace {

using RowMatrix3d = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

class PyRenderer {
 public:
  PyRenderer(int width, int height, int num_model_slots)
      : renderer_(std::make_unique<zebra_pose::GtRenderer>(width, height, num_model_slots)) {}

  zebra_pose::GtRenderer& get() {
    if (!renderer_) {
      throw std::runtime_error("renderer is closed");
    }
    return *renderer_;
  }

  void close() { renderer_.reset(); }

 private:
  std::unique_ptr<zebra_pose::GtRenderer> renderer_;
};

// Poses arrive as float64 (like the original module) and are rounded to float32 as before.
Eigen::Matrix3f to_rotation(const RowMatrix3d& rotation) { return rotation.cast<float>(); }

Eigen::Vector3f to_translation(const Eigen::Vector3d& translation) { return translation.cast<float>(); }

}  // namespace

PYBIND11_MODULE(_renderer, m) {
  m.doc() = "Headless OpenGL renderer for zebra_pose ground-truth code images and depth (EGL).";

  py::class_<PyRenderer>(m, "Renderer")
      .def(py::init<int, int, int>(), py::arg("width"), py::arg("height"), py::arg("num_model_slots") = 1,
           "Create an offscreen renderer (one OpenGL context) of the given image size.")
      .def_property_readonly("width", [](PyRenderer& self) { return self.get().width(); })
      .def_property_readonly("height", [](PyRenderer& self) { return self.get().height(); })
      .def_property_readonly(
          "gl_description", [](PyRenderer& self) { return self.get().gl_description(); },
          "OpenGL vendor / renderer / version.")
      .def(
          "set_intrinsics",
          [](PyRenderer& self, float fx, float fy, float cx, float cy) { self.get().set_intrinsics(fx, fy, cx, cy); },
          py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"), "Pinhole intrinsics in pixels.")
      .def(
          "set_clip_planes",
          [](PyRenderer& self, float near_plane, float far_plane) {
            self.get().set_clip_planes(near_plane, far_plane);
          },
          py::arg("near"), py::arg("far"), "Near/far clip planes in renderer units (default 30 / 250).")
      .def_property_readonly("clip_planes",
                             [](PyRenderer& self) {
                               const auto& camera = self.get().camera();
                               return py::make_tuple(camera.near_plane(), camera.far_plane());
                             })
      .def(
          "bind_model",
          [](PyRenderer& self, int model_id, const std::string& path, float scale) {
            self.get().bind_model(model_id, path, scale);
          },
          py::arg("model_id"), py::arg("path"), py::arg("scale"),
          "Load a mesh (PLY/OBJ) into a slot, positions multiplied by `scale`.")
      .def(
          "render_code_image",
          [](PyRenderer& self, int model_id, const RowMatrix3d& rotation, const Eigen::Vector3d& translation) {
            zebra_pose::ColorImage image;
            {
              py::gil_scoped_release release;
              image = self.get().render_code_image(model_id, to_rotation(rotation), to_translation(translation));
            }
            py::array_t<unsigned char> out({image.height, image.width, 3});
            std::copy(image.bgr.begin(), image.bgr.end(), out.mutable_data());
            return out;
          },
          py::arg("model_id"), py::arg("R"), py::arg("t"),
          "Render the coloured mesh at pose (R, t) (model -> camera, renderer units). "
          "Returns uint8 HxWx3 in BGR order (as written to the GT PNG files).")
      .def(
          "render_depth",
          [](PyRenderer& self, int model_id, const RowMatrix3d& rotation, const Eigen::Vector3d& translation) {
            zebra_pose::DepthImage depth;
            {
              py::gil_scoped_release release;
              depth = self.get().render_depth(model_id, to_rotation(rotation), to_translation(translation));
            }
            return py::array_t<float>({depth.rows(), depth.cols()}, depth.data());
          },
          py::arg("model_id"), py::arg("R"), py::arg("t"),
          "Render the linear depth (renderer units, 0 = background) at pose (R, t). Returns float32 HxW.")
      .def("close", &PyRenderer::close, "Release the OpenGL context.");
}
