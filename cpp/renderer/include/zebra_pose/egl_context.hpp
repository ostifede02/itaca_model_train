// Headless OpenGL 3.3 core context with EGL (no window, no X server).
//
// Replaces the GLFW window of the original renderer. Display selection order:
//   1. EGL device platform (GPU, e.g. NVIDIA in Docker); ITACA_EGL_DEVICE=<index> picks a device,
//   2. Mesa surfaceless platform (CPU llvmpipe or GPU via Mesa),
//   3. the default EGL display.
// The context is made current without a surface (EGL_KHR_surfaceless_context) when
// possible, otherwise with a 1x1 pbuffer; rendering always goes to an FBO.
#pragma once

#include <string>

#include <EGL/egl.h>

namespace zebra_pose {

class EglContext {
 public:
  EglContext();
  ~EglContext();
  EglContext(const EglContext&) = delete;
  EglContext& operator=(const EglContext&) = delete;

  /// Make this context current on the calling thread.
  void make_current() const;

  /// "vendor / renderer / version" of the OpenGL implementation.
  std::string description() const;

 private:
  EGLDisplay display_ = EGL_NO_DISPLAY;
  EGLContext context_ = EGL_NO_CONTEXT;
  EGLSurface surface_ = EGL_NO_SURFACE;
};

}  // namespace zebra_pose
