#include "zebra_pose/egl_context.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <EGL/eglext.h>

#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>

namespace zebra_pose {
namespace {

bool has_extension(const char* extensions, const char* name) {
  if (extensions == nullptr) {
    return false;
  }
  const std::size_t length = std::strlen(name);
  for (const char* p = extensions; (p = std::strstr(p, name)) != nullptr; p += length) {
    const bool starts = (p == extensions) || p[-1] == ' ';
    const bool ends = p[length] == ' ' || p[length] == '\0';
    if (starts && ends) {
      return true;
    }
  }
  return false;
}

EGLDisplay try_initialize(EGLDisplay display) {
  if (display == EGL_NO_DISPLAY) {
    return EGL_NO_DISPLAY;
  }
  EGLint major = 0;
  EGLint minor = 0;
  if (eglInitialize(display, &major, &minor) != EGL_TRUE) {
    return EGL_NO_DISPLAY;
  }
  return display;
}

EGLDisplay open_display() {
  const char* client_extensions = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
  auto get_platform_display =
      reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));

  // 1. GPU devices (EGL_EXT_platform_device).
  if (get_platform_display != nullptr && has_extension(client_extensions, "EGL_EXT_platform_device")) {
    auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    if (query_devices != nullptr) {
      EGLint count = 0;
      query_devices(0, nullptr, &count);
      std::vector<EGLDeviceEXT> devices(static_cast<std::size_t>(count));
      if (count > 0 && query_devices(count, devices.data(), &count) == EGL_TRUE) {
        int first = 0;
        int last = count;
        if (const char* requested = std::getenv("ITACA_EGL_DEVICE")) {
          first = std::atoi(requested);
          last = first + 1;
          if (first < 0 || first >= count) {
            throw std::runtime_error("ITACA_EGL_DEVICE is out of range");
          }
        }
        for (int i = first; i < last; ++i) {
          const EGLDisplay display = try_initialize(
              get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[static_cast<std::size_t>(i)], nullptr));
          if (display != EGL_NO_DISPLAY) {
            return display;
          }
        }
      }
    }
  }
  // 2. Mesa surfaceless.
  if (get_platform_display != nullptr && has_extension(client_extensions, "EGL_MESA_platform_surfaceless")) {
    const EGLDisplay display =
        try_initialize(get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr));
    if (display != EGL_NO_DISPLAY) {
      return display;
    }
  }
  // 3. Default display.
  const EGLDisplay display = try_initialize(eglGetDisplay(EGL_DEFAULT_DISPLAY));
  if (display == EGL_NO_DISPLAY) {
    throw std::runtime_error(
        "EGL: no usable display. Install an EGL driver (Mesa: libegl1-mesa / libegl-mesa0; NVIDIA: run the "
        "container with NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility).");
  }
  return display;
}

}  // namespace

EglContext::EglContext() {
  display_ = open_display();

  if (eglBindAPI(EGL_OPENGL_API) != EGL_TRUE) {
    throw std::runtime_error("EGL: desktop OpenGL API not supported");
  }

  const EGLint config_attributes[] = {EGL_SURFACE_TYPE,
                                      EGL_PBUFFER_BIT,
                                      EGL_RENDERABLE_TYPE,
                                      EGL_OPENGL_BIT,
                                      EGL_RED_SIZE,
                                      8,
                                      EGL_GREEN_SIZE,
                                      8,
                                      EGL_BLUE_SIZE,
                                      8,
                                      EGL_DEPTH_SIZE,
                                      24,
                                      EGL_NONE};
  EGLConfig config = nullptr;
  EGLint num_configs = 0;
  if (eglChooseConfig(display_, config_attributes, &config, 1, &num_configs) != EGL_TRUE || num_configs < 1) {
    eglTerminate(display_);
    throw std::runtime_error("EGL: no suitable framebuffer configuration");
  }

  const EGLint context_attributes[] = {
      EGL_CONTEXT_MAJOR_VERSION,           3,       EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
      EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, context_attributes);
  if (context_ == EGL_NO_CONTEXT) {
    eglTerminate(display_);
    throw std::runtime_error("EGL: cannot create an OpenGL 3.3 core context");
  }

  const char* display_extensions = eglQueryString(display_, EGL_EXTENSIONS);
  if (!has_extension(display_extensions, "EGL_KHR_surfaceless_context")) {
    const EGLint pbuffer_attributes[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
    surface_ = eglCreatePbufferSurface(display_, config, pbuffer_attributes);
    if (surface_ == EGL_NO_SURFACE) {
      eglDestroyContext(display_, context_);
      eglTerminate(display_);
      throw std::runtime_error("EGL: cannot create a pbuffer surface");
    }
  }
  make_current();
}

EglContext::~EglContext() {
  if (display_ != EGL_NO_DISPLAY) {
    eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (surface_ != EGL_NO_SURFACE) {
      eglDestroySurface(display_, surface_);
    }
    if (context_ != EGL_NO_CONTEXT) {
      eglDestroyContext(display_, context_);
    }
    eglTerminate(display_);
  }
}

void EglContext::make_current() const {
  if (eglMakeCurrent(display_, surface_, surface_, context_) != EGL_TRUE) {
    throw std::runtime_error("EGL: cannot make the context current");
  }
}

std::string EglContext::description() const {
  auto text = [](GLenum name) {
    const auto* value = reinterpret_cast<const char*>(glGetString(name));
    return std::string(value != nullptr ? value : "?");
  };
  return text(GL_VENDOR) + " / " + text(GL_RENDERER) + " / " + text(GL_VERSION);
}

}  // namespace zebra_pose
