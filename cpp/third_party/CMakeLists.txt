# ------------------------------------------------------------------------------
# Progressive-X (https://github.com/danini/progressive-x, MIT) + Graph-Cut RANSAC (BSD)
#
# The submodule is compiled from its unmodified sources with our own targets rather
# than add_subdirectory(): the upstream CMakeLists forces CMAKE_BUILD_TYPE, adds
# "-ansi", builds a sample application and writes into the source tree.
#
# Single compatibility fix: upstream bindings.cpp uses the PYBIND11_PLUGIN macro,
# which pybind11 3.x removed. A patched copy is generated in the build directory
# (the submodule stays untouched). The algorithm is unchanged.
# ------------------------------------------------------------------------------
if(NOT ZEBRA_POSE_BUILD_PROGRESSIVEX)
  return()
endif()

set(PROGX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/progressive-x")
if(NOT EXISTS "${PROGX_DIR}/src/pyprogressivex/src/bindings.cpp")
  message(FATAL_ERROR "Progressive-X submodule missing. Run: git submodule update --init --recursive")
endif()

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED)
find_package(gflags REQUIRED)
find_package(glog REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

set(GCRANSAC_INCLUDE "${PROGX_DIR}/graph-cut-ransac/src/pygcransac/include")
set(PROGX_INCLUDE "${PROGX_DIR}/src/pyprogressivex/include")

# Graph-Cut RANSAC (static here; upstream builds a shared library with the same sources)
file(GLOB_RECURSE GCRANSAC_SOURCES CONFIGURE_DEPENDS "${GCRANSAC_INCLUDE}/*.cpp")
add_library(graph_cut_ransac STATIC ${GCRANSAC_SOURCES})
target_include_directories(graph_cut_ransac SYSTEM PUBLIC "${GCRANSAC_INCLUDE}")
target_link_libraries(graph_cut_ransac PUBLIC ${OpenCV_LIBS} Eigen3::Eigen)
target_compile_options(graph_cut_ransac PRIVATE -w)
# relative_pose/bundle.cpp contains an ill-formed, never-instantiated template body
# (assignment to Eigen::Matrix::R). GCC >= 14 rejects it by default (-Wtemplate-body).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)
  target_compile_options(graph_cut_ransac PRIVATE -Wno-template-body)
endif()

# Progressive-X core
file(GLOB_RECURSE PROGX_SOURCES CONFIGURE_DEPENDS "${PROGX_INCLUDE}/*.cpp")
add_library(progressive_x STATIC ${PROGX_SOURCES} "${PROGX_DIR}/src/pyprogressivex/src/progressivex_python.cpp")
target_include_directories(progressive_x SYSTEM PUBLIC "${PROGX_INCLUDE}")
target_compile_definitions(progressive_x PUBLIC USE_OPENMP)
target_link_libraries(
  progressive_x
  PUBLIC graph_cut_ransac
         ${OpenCV_LIBS}
         Eigen3::Eigen
         glog::glog
         gflags
         OpenMP::OpenMP_CXX)
target_compile_options(progressive_x PRIVATE -w)

# Python module "pyprogressivex" (same module name and API as upstream)
file(READ "${PROGX_DIR}/src/pyprogressivex/src/bindings.cpp" PROGX_BINDINGS)
string(REPLACE "PYBIND11_PLUGIN(pyprogressivex) {" "PYBIND11_MODULE(pyprogressivex, m) {" PROGX_BINDINGS
               "${PROGX_BINDINGS}")
string(REGEX REPLACE "py::module m\\(\"pyprogressivex\", (R\"doc\\()" "m.doc() = \\1" PROGX_BINDINGS
                     "${PROGX_BINDINGS}")
string(REPLACE ")doc\");" ")doc\";" PROGX_BINDINGS "${PROGX_BINDINGS}")
string(REPLACE "return m.ptr();" "" PROGX_BINDINGS "${PROGX_BINDINGS}")
set(PROGX_BINDINGS_PATCHED "${CMAKE_CURRENT_BINARY_DIR}/pyprogressivex_bindings.cpp")
file(
  GENERATE
  OUTPUT "${PROGX_BINDINGS_PATCHED}"
  CONTENT "${PROGX_BINDINGS}")

pybind11_add_module(pyprogressivex "${PROGX_BINDINGS_PATCHED}")
target_include_directories(pyprogressivex PRIVATE "${PROGX_DIR}/src/pyprogressivex/src")
target_link_libraries(pyprogressivex PRIVATE progressive_x)
target_compile_options(pyprogressivex PRIVATE -w)
install(TARGETS pyprogressivex LIBRARY DESTINATION "${ZEBRA_POSE_PYTHON_INSTALL_DIR}")
