#version 450

layout(location = 0) in vec3 in_position;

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

void main() {
	gl_Position = scene.light_view_projection * object.model * vec4(in_position, 1.0);
}
