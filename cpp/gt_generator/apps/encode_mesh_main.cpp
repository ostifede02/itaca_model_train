// zebra_pose_encode_mesh: command-line front end of the surface encoder.
//
// Same positional arguments as the original Generate_Mesh_with_GT_Color tool:
//   zebra_pose_encode_mesh <divisions_per_level> <levels> <input.obj> <output_table.txt> <output_colored.ply>
//                         [--verbose]
// Example (zebra_pose default, 2^16 classes):
//   zebra_pose_encode_mesh 2 16 models/obj_000001.obj models_GT_color/Class_CorresPoint000001.txt
//                       models_GT_color/obj_000001.ply
#include <cstring>
#include <exception>
#include <iostream>
#include <string>

#include "zebra_pose/surface_encoder.hpp"

namespace {

void print_usage(const char* program) {
  std::cerr << "usage: " << program
            << " <divisions_per_level> <levels> <input.obj> <output_table.txt> <output_colored.ply> [--verbose]\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6 || argc > 7) {
    print_usage(argv[0]);
    return 2;
  }
  zebra_pose::EncoderOptions options;
  try {
    options.divisions_per_level = std::stoi(argv[1]);
    options.levels = std::stoi(argv[2]);
  } catch (const std::exception&) {
    print_usage(argv[0]);
    return 2;
  }
  if (argc == 7) {
    if (std::strcmp(argv[6], "--verbose") != 0) {
      print_usage(argv[0]);
      return 2;
    }
    options.verbose = true;
  }

  try {
    const zebra_pose::SurfaceEncoding encoding = zebra_pose::encode_mesh_file(argv[3], argv[4], argv[5], options);
    std::cout << "encoded " << encoding.vertex_class.size() << " vertices / " << encoding.face_class.size()
              << " faces into " << encoding.num_classes << " classes\n";
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
