#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;
layout(location = 2) in vec3 in_normal;
layout(location = 3) in vec2 in_uv;

layout(std140, set = 0, binding = 0) uniform Scene {
	mat4 view_projection;
	vec4 camera_position;
	vec4 camera_forward;
	vec4 ambient;
	vec4 directional_direction;
	vec4 directional_color;
	uvec4 light_counts;
	mat4 light_view_projection;
	vec4 shadow_parameters;
} scene;

layout(std140, set = 1, binding = 0) uniform Model {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular_shininess;
	vec4 parameters;
} object;

layout(location = 0) out vec3 v_color;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_world_position;
layout(location = 3) out vec2 v_uv;

void main() {
	vec4 world_position = object.model * vec4(in_position, 1.0);
	gl_Position = scene.view_projection * world_position;
	v_world_position = world_position.xyz;
	v_normal = mat3(object.normal_matrix) * in_normal;
	v_color = in_color;
	v_uv = in_uv;
}
