#version 450

layout(location = 0) in vec3 v_color;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec3 v_world_position;
layout(location = 3) in vec2 v_uv;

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

layout(set = 1, binding = 1) uniform sampler2D texSampler;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;
layout(push_constant) uniform PushConstants {
	float time;
	uint non_trivial;
} pc;

struct PointLight { vec4 position; vec4 color_intensity; };
struct SpotLight { vec4 position; vec4 direction; vec4 color_intensity; vec4 cone; };
layout(std430, set = 0, binding = 1) readonly buffer PointLights { PointLight points[]; };
layout(std430, set = 0, binding = 2) readonly buffer SpotLights { SpotLight spots[]; };

layout(location = 0) out vec4 out_color;

vec3 safeNormalize(vec3 value) {
	return value * inversesqrt(max(dot(value, value), 1e-12));
}

vec3 blinnPhong(vec3 n, vec3 v, vec3 l, vec3 radiance, vec3 albedo) {
	float diffuse = max(dot(n, l), 0.0);
	if (diffuse <= 0.0) return vec3(0.0);
	vec3 h = safeNormalize(l + v);
	float specular = pow(max(dot(n, h), 0.0), object.specular_shininess.w);
	return radiance * (albedo * diffuse + object.specular_shininess.rgb * specular);
}

float sunVisibility() {
	if (scene.shadow_parameters.x < 0.5) return 1.0;
	vec4 light_position = scene.light_view_projection * vec4(v_world_position, 1.0);
	vec3 projected = light_position.xyz / light_position.w;
	vec2 uv = projected.xy * 0.5 + 0.5;
	if (projected.z <= 0.0 || projected.z >= 1.0 ||
		any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
	return texture(shadowMap, vec3(uv, projected.z));
}

void main() {
	vec2 final_uv = v_uv;
	vec3 sampled_color = texture(texSampler, final_uv).rgb;
	if (pc.non_trivial == 1 && object.parameters.y < 0.5) {
		float angle = pc.time * 2.0f;
		vec2 center = vec2(0.5);
		vec2 rot_uv = vec2(
			cos(angle) * (v_uv.x - center.x) - sin(angle) * (v_uv.y - center.y),
			sin(angle) * (v_uv.x - center.x) + cos(angle) * (v_uv.y - center.y)
		) + center;
		vec2 texel = 1.0 / vec2(textureSize(texSampler, 0));
		vec3 sample2 = texture(texSampler, rot_uv + texel * 5.0).rgb;
		vec3 sample3 = texture(texSampler, rot_uv - texel * 5.0).rgb;
		sampled_color = mix(sampled_color, sample2 * sample3, 0.5);
	}
	if (object.parameters.y > 1.5) {
		sampled_color = vec3(1.0);
	} else if (object.parameters.y > 0.5) {
		float tile = mod(floor(v_uv.x) + floor(v_uv.y), 2.0);
		sampled_color = mix(vec3(0.55, 0.60, 0.66), vec3(0.80, 0.84, 0.88), tile);
	}
	vec3 n = safeNormalize(v_normal);
	if (object.parameters.y > 0.5 && !gl_FrontFacing) n = -n;
	vec3 v = safeNormalize(scene.camera_position.w > 0.5
		? -scene.camera_forward.xyz : scene.camera_position.xyz - v_world_position);
	vec3 vert_color = mix(vec3(1.0), v_color, object.parameters.x);
	vec3 albedo = sampled_color * object.albedo.rgb * vert_color;
	vec3 color = albedo * scene.ambient.rgb * scene.ambient.w;
	color += sunVisibility() * blinnPhong(n, v, safeNormalize(-scene.directional_direction.xyz),
		scene.directional_color.rgb * scene.directional_color.w, albedo);
	for (uint i = 0; i < scene.light_counts.x; ++i) {
		vec3 to_light = points[i].position.xyz - v_world_position;
		float distance_squared = max(dot(to_light, to_light), 1e-4);
		vec3 radiance = points[i].color_intensity.rgb * points[i].color_intensity.w / distance_squared;
		color += blinnPhong(n, v, safeNormalize(to_light), radiance, albedo);
	}
	for (uint i = 0; i < scene.light_counts.y; ++i) {
		vec3 to_light = spots[i].position.xyz - v_world_position;
		float distance_squared = max(dot(to_light, to_light), 1e-4);
		vec3 l = safeNormalize(to_light);
		float cos_angle = dot(-l, safeNormalize(spots[i].direction.xyz));
		float inner = spots[i].cone.x;
		float outer = spots[i].cone.y;
		float cone_weight = inner > outer ? smoothstep(outer, inner, cos_angle) : step(outer, cos_angle);
		vec3 radiance = spots[i].color_intensity.rgb * spots[i].color_intensity.w * cone_weight / distance_squared;
		color += blinnPhong(n, v, l, radiance, albedo);
	}
	out_color = vec4(color, object.albedo.a);
}
