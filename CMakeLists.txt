cmake_minimum_required(VERSION 3.24)

# C++ parts of the zebra_pose model: surface encoder, EGL ground-truth renderer, Progressive-X.
project(
  itaca_model_train
  VERSION 0.1.0
  DESCRIPTION "C++ extensions of itaca_model_train (zebra_pose)"
  LANGUAGES C CXX)

# ------------------------------------------------------------------------------
# Options
# ------------------------------------------------------------------------------
option(ZEBRA_POSE_BUILD_PROGRESSIVEX "Build the Progressive-X Python module (pyprogressivex)" ON)
option(ZEBRA_POSE_BUILD_GT_ENCODER "Build the surface encoder (PCL + OpenCV)" ON)
option(ZEBRA_POSE_BUILD_RENDERER "Build the headless (EGL) OpenGL code/depth renderer" ON)
option(ZEBRA_POSE_BUILD_PYTHON "Build the pybind11 modules" ON)
option(ZEBRA_POSE_BUILD_TESTS "Build the C++ tests (CTest)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Install locations. Under scikit-build-core (pip install) the Python modules go to
# site-packages; in a plain CMake build they go to <prefix>/lib/python.
if(SKBUILD)
  set(ZEBRA_POSE_PYTHON_INSTALL_DIR "${SKBUILD_PLATLIB_DIR}")
  set(ZEBRA_POSE_BIN_INSTALL_DIR "${SKBUILD_PLATLIB_DIR}/itaca_model_train/models/zebra_pose/bin")
else()
  include(GNUInstallDirs)
  set(ZEBRA_POSE_PYTHON_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/python")
  set(ZEBRA_POSE_BIN_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
endif()

if(ZEBRA_POSE_BUILD_PYTHON OR ZEBRA_POSE_BUILD_PROGRESSIVEX)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
endif()

if(ZEBRA_POSE_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(cpp)
