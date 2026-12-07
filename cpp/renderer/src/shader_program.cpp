#include "shader_program.hpp"

#include <stdexcept>
#include <string>

#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>

namespace zebra_pose {

const char* const kGroundTruthVertexShader = R"glsl(#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec4 aColor;
layout (location = 2) in vec3 aNormal;

out vec4 Color_;

uniform mat4 K_Matrix;

void main()
{
    gl_Position = K_Matrix * vec4(aPos.x, aPos.y, aPos.z, 1.0);
    Color_ = aColor;
}
)glsl";

const char* const kGroundTruthFragmentShader = R"glsl(#version 330 core
out vec4 FragColor;

in vec4 Color_;

void main()
{
    FragColor = Color_;
}
)glsl";

namespace {

unsigned int compile(GLenum type, const char* source) {
  const unsigned int shader = glCreateShader(type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (ok == GL_FALSE) {
    char log[1024];
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    glDeleteShader(shader);
    throw std::runtime_error(std::string("shader compilation failed: ") + log);
  }
  return shader;
}

}  // namespace

ShaderProgram::ShaderProgram(const char* vertex_source, const char* fragment_source) {
  const unsigned int vertex = compile(GL_VERTEX_SHADER, vertex_source);
  const unsigned int fragment = compile(GL_FRAGMENT_SHADER, fragment_source);
  id_ = glCreateProgram();
  glAttachShader(id_, vertex);
  glAttachShader(id_, fragment);
  glLinkProgram(id_);
  glDeleteShader(vertex);
  glDeleteShader(fragment);
  GLint ok = 0;
  glGetProgramiv(id_, GL_LINK_STATUS, &ok);
  if (ok == GL_FALSE) {
    char log[1024];
    glGetProgramInfoLog(id_, sizeof(log), nullptr, log);
    glDeleteProgram(id_);
    throw std::runtime_error(std::string("shader linking failed: ") + log);
  }
}

ShaderProgram::~ShaderProgram() { glDeleteProgram(id_); }

void ShaderProgram::use() const { glUseProgram(id_); }

int ShaderProgram::uniform_location(const char* name) const { return glGetUniformLocation(id_, name); }

}  // namespace zebra_pose
