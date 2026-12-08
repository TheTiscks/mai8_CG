#include "application.hpp"
#include "ico_pipeline.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace application {

namespace {
	int current_texture_index = 0;
	bool use_non_trivial = false;
	bool show_light_helpers = false;
	// transform params - n2
	float pos[3]   = { 0.0f, 0.0f, 0.0f };
	float rot[3]   = { 0.0f, 0.0f, 0.0f }; // degs
	float scale[3] = { 1.0f, 1.0f, 1.0f };
	// orthoproj - n1
	bool  use_ortho    = false;
	float fov_deg      = 60.0f;
	float ortho_size   = 1.5f;
	float near_plane   = 0.1f;
	float far_plane    = 100.0f;
	glm::vec3 camera_position{4.0f, 3.5f, 7.0f};
	float camera_rotation[3] = {-120.0f, -26.0f, 0.0f};
	float camera_speed = 2.0f;
	// color - n4,5
	float tint[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	float specular[3] = {0.7f, 0.7f, 0.7f};
	float shininess = 32.0f;
	bool use_vertex_colors = true;
	glm::vec4 ambient{1.0f, 1.0f, 1.0f, 0.15f};
	glm::vec3 directional_direction{-0.4f, -0.8f, -0.5f};
	glm::vec4 directional_color{1.0f, 1.0f, 1.0f, 1.0f};
	bool shadows_enabled = true;
	float shadow_half_extent = 8.0f;
	float shadow_depth_bias = 1.25f;
	float shadow_slope_bias = 1.75f;
	std::vector<ico::PointLight> point_lights;
	struct EditableSpot {
		ico::SpotLight light;
		float inner_angle = 15.0f;
		float outer_angle = 25.0f;
	};
	std::vector<EditableSpot> spot_lights;
	std::vector<ico::SpotLight> gpu_spot_lights;
	bool buffers_ok = true;
	// animation - n3
	bool  anim_playing   = true;
	float anim_speed     = 1.0f;
	float anim_time      = 0.0f;
	float traj_radius    = 1.5f;
	float traj_height    = 1.0f;
	float traj_freq_x    = 1.0f;
	float traj_freq_y    = 2.0f;
	float traj_freq_z    = 3.0f;
	float traj_rot_amp   = 60.0f;
	// данные кадра в update, render
	ico::SceneData g_scene;
	ico::ModelData g_model;
	ico::ModelData g_floor;
	ico::ModelData g_wall;

	glm::vec3 cameraForward() {
		const float yaw = glm::radians(camera_rotation[0]);
		const float pitch = glm::radians(camera_rotation[1]);
		return glm::vec3(std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch));
	}

	glm::vec3 cameraUp() {
		const glm::vec3 forward = cameraForward();
		const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
		const glm::vec3 up = glm::cross(right, forward);
		return glm::vec3(glm::rotate(glm::mat4(1.0f), glm::radians(camera_rotation[2]), forward) * glm::vec4(up, 0));
	}

	void updateCameraInput(float dt) {
		const auto& io = ImGui::GetIO();
		if (!io.WantCaptureMouse) {
			if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
				camera_rotation[0] += io.MouseDelta.x * 0.15f;
				camera_rotation[1] -= io.MouseDelta.y * 0.15f;
			}
			if (!use_ortho) fov_deg -= io.MouseWheel * 2.0f;
		}
		camera_rotation[0] = std::remainder(camera_rotation[0], 360.0f);
		camera_rotation[1] = std::clamp(camera_rotation[1], -89.0f, 89.0f);
		fov_deg = std::clamp(fov_deg, 20.0f, 120.0f);
		if (!io.WantCaptureKeyboard) {
			const glm::vec3 forward = cameraForward();
			const glm::vec3 right = glm::normalize(glm::cross(forward, cameraUp()));
			glm::vec3 movement(0.0f);
			if (ImGui::IsKeyDown(ImGuiKey_W)) movement += forward;
			if (ImGui::IsKeyDown(ImGuiKey_S)) movement -= forward;
			if (ImGui::IsKeyDown(ImGuiKey_D)) movement += right;
			if (ImGui::IsKeyDown(ImGuiKey_A)) movement -= right;
			if (ImGui::IsKeyDown(ImGuiKey_E)) movement.y += 1.0f;
			if (ImGui::IsKeyDown(ImGuiKey_Q)) movement.y -= 1.0f;
			if (glm::dot(movement, movement) > 0.0f)
				camera_position += glm::normalize(movement) * camera_speed * dt * (io.KeyShift ? 3.0f : 1.0f);
		}
	}

	void colorIntensity(const char* label, glm::vec4& value) {
		ImGui::PushID(label);
		ImGui::ColorEdit3("Color", glm::value_ptr(value));
		ImGui::DragFloat("Intensity", &value.w, 0.05f, 0.0f, 1000.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::PopID();
	}

	void lightingUI() {
		ImGui::Checkbox("Show Light Helpers (Debug)", &show_light_helpers);
		if (ImGui::CollapsingHeader("Ambient light")) colorIntensity("Ambient", ambient);
		if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::DragFloat3("Direction (rays)", glm::value_ptr(directional_direction), 0.01f);
			colorIntensity("Directional", directional_color);
		}
		if (ImGui::CollapsingHeader("Point lights")) {
			ImGui::Text("Count: %zu", point_lights.size());
			ImGui::BeginDisabled(point_lights.size() >= ico::maxPointLights());
			if (ImGui::Button("Add point light")) point_lights.emplace_back();
			ImGui::EndDisabled();
			for (size_t i = 0; i < point_lights.size();) {
				ImGui::PushID(static_cast<int>(i));
				bool remove = false;
				if (ImGui::TreeNodeEx("Point", ImGuiTreeNodeFlags_DefaultOpen, "Point %zu", i + 1)) {
					auto& light = point_lights[i];
					ImGui::DragFloat3("Position", glm::value_ptr(light.position), 0.05f);
					colorIntensity("Point", light.color_intensity);
					remove = ImGui::Button("Remove point light");
					ImGui::TreePop();
				}
				ImGui::PopID();
				if (remove) point_lights.erase(point_lights.begin() + static_cast<std::ptrdiff_t>(i));
				else ++i;
			}
		}
		if (ImGui::CollapsingHeader("Spot lights")) {
			ImGui::Text("Count: %zu", spot_lights.size());
			ImGui::BeginDisabled(spot_lights.size() >= ico::maxSpotLights());
			if (ImGui::Button("Add spot light")) spot_lights.emplace_back();
			ImGui::EndDisabled();
			ImGui::TextWrapped("Cone angles are measured from the spotlight axis. Equal angles give a hard edge.");
			for (size_t i = 0; i < spot_lights.size();) {
				ImGui::PushID(static_cast<int>(i));
				bool remove = false;
				if (ImGui::TreeNodeEx("Spot", ImGuiTreeNodeFlags_DefaultOpen, "Spot %zu", i + 1)) {
					auto& spot = spot_lights[i];
					ImGui::DragFloat3("Position", glm::value_ptr(spot.light.position), 0.05f);
					ImGui::DragFloat3("Direction", glm::value_ptr(spot.light.direction), 0.01f);
					colorIntensity("Spot", spot.light.color_intensity);
					ImGui::SliderFloat("Inner angle", &spot.inner_angle, 0.0f, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
					ImGui::SliderFloat("Outer angle", &spot.outer_angle, spot.inner_angle, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
					spot.outer_angle = std::max(spot.inner_angle, spot.outer_angle);
					remove = ImGui::Button("Remove spot light");
					ImGui::TreePop();
				}
				ImGui::PopID();
				if (remove) spot_lights.erase(spot_lights.begin() + static_cast<std::ptrdiff_t>(i));
				else ++i;
			}
		}
	}
	}

	bool initialize() {
		return ico::init();
	}

	void shutdown() {
		auto& ctx = graphics::internal::context;
		vkQueueWaitIdle(ctx.graphics_queue);
		ico::destroy();
	}

	void update(double time) {
		static double prev_time = 0.0;
		double dt = time - prev_time;
		prev_time = time;
		if (dt < 0.0)   dt = 0.0;
		if (dt > 0.1)   dt = 0.1;
		if (anim_playing) {
			anim_time += static_cast<float>(dt) * anim_speed;
		}
		// ui
		ImGui::SetNextWindowSize(ImVec2(380, 650), ImGuiCond_FirstUseEver);
		ImGui::Begin("Controls");
		if (!buffers_ok) ImGui::TextWrapped("Could not upload scene data.");
		if (ImGui::CollapsingHeader("Sun shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::Checkbox("Enable shadows", &shadows_enabled);
			ImGui::SliderFloat("Shadow ortho half-size", &shadow_half_extent, 2.0f, 25.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			const float side = 2.0f * shadow_half_extent;
			ImGui::Text("Coverage: %.1f x %.1f; area: %.1f", side, side, side * side);
			ImGui::SliderFloat("Depth bias", &shadow_depth_bias, 0.0f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Slope depth bias", &shadow_slope_bias, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::Text("Shadow map: %u x %u", ico::SHADOW_MAP_SIZE, ico::SHADOW_MAP_SIZE);
			ImGui::TextWrapped("Sun orientation: Directional light / Direction (rays).");
		}
		if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::DragFloat3("Camera position", glm::value_ptr(camera_position), 0.05f);
			ImGui::SliderFloat("Yaw", &camera_rotation[0], -180.0f, 180.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Pitch", &camera_rotation[1], -89.0f, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Roll", &camera_rotation[2], -180.0f, 180.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Move speed", &camera_speed, 0.1f, 20.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			if (ImGui::Button("Reset camera")) {
				camera_position = glm::vec3(4.0f, 3.5f, 7.0f);
				camera_rotation[0] = -120.0f;
				camera_rotation[1] = -26.0f;
				camera_rotation[2] = 0.0f;
				fov_deg = 60.0f;
			}
			ImGui::TextWrapped("WASD: move; Q/e: down/up; Shift: faster. RMB to look; wheel: FOV");
		}
		// orthproj - n1
		if (ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
			int proj_mode = use_ortho ? 1 : 0;
			ImGui::RadioButton("Perspective",  &proj_mode, 0); ImGui::SameLine();
			ImGui::RadioButton("Orthographic", &proj_mode, 1);
			use_ortho = (proj_mode == 1);
			if (use_ortho) {
				ImGui::SliderFloat("Ortho size", &ortho_size, 0.2f, 5.0f);
			} else {
				ImGui::SliderFloat("FOV (deg)", &fov_deg, 20.0f, 120.0f);
			}
			ImGui::SliderFloat("Near", &near_plane, 0.01f, 1.0f);
			ImGui::SliderFloat("Far",  &far_plane, 10.0f, 200.0f);
		}
		// n2
		if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::DragFloat3("Position",     pos,   0.01f, -10.0f, 10.0f);
			ImGui::SliderFloat3("Rotation",   rot,   -180.0f, 180.0f, "%.1f deg");
			ImGui::SliderFloat3("Scale",      scale, 0.05f, 5.0f);
			if (ImGui::Button("Reset transform")) {
				pos[0] = pos[1] = pos[2] = 0.0f;
				rot[0] = rot[1] = rot[2] = 0.0f;
				scale[0] = scale[1] = scale[2] = 1.0f;
			}
		}
		// n3
		if (ImGui::CollapsingHeader("Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
			if (anim_playing) {
				if (ImGui::Button("Pause"))  anim_playing = false;
			} else {
				if (ImGui::Button("Play"))   anim_playing = true;
			}
			ImGui::SameLine();
			if (ImGui::Button("Reset"))      anim_time = 0.0f;

			ImGui::SliderFloat("Speed",             &anim_speed,   0.0f, 5.0f);
			ImGui::SliderFloat("Trajectory radius", &traj_radius,  0.0f, 5.0f);
			ImGui::SliderFloat("Trajectory height", &traj_height,  0.0f, 5.0f);
			ImGui::SliderFloat("Frequency X",       &traj_freq_x,  0.0f, 5.0f);
			ImGui::SliderFloat("Frequency Y",       &traj_freq_y,  0.0f, 5.0f);
			ImGui::SliderFloat("Frequency Z",       &traj_freq_z,  0.0f, 5.0f);
			ImGui::SliderFloat("Rotation amount",   &traj_rot_amp, 0.0f, 180.0f);
			ImGui::Text("anim_time = %.2f s", anim_time);
		}
		// n4,5
		if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::ColorEdit4("Albedo / tint", tint);
			ImGui::Checkbox("Use procedural vertex colors", &use_vertex_colors);
			ImGui::ColorEdit3("Specular color", specular);
			ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			std::vector<std::string> tex_names_str;
			std::vector<const char*> tex_names_ptr;
			for (size_t i = 0; i < ico::getTextureCount(); ++i) {
				tex_names_str.push_back(ico::getTextureName(i));
			}
			for (const auto& str : tex_names_str) {
				tex_names_ptr.push_back(str.c_str());
			}
			if (!tex_names_ptr.empty()) {
				ImGui::Combo("Texture", &current_texture_index, tex_names_ptr.data(), tex_names_ptr.size());
			}
			ImGui::Checkbox("Use Non-Trivial Sampling", &use_non_trivial);
			if (ImGui::Button("Reset tint")) {
				tint[0] = tint[1] = tint[2] = tint[3] = 1.0f;
			}
		}
		lightingUI();
		ImGui::End();
		updateCameraInput(static_cast<float>(dt));
		near_plane = std::clamp(near_plane, 0.01f, 1.0f);
		far_plane = std::clamp(far_plane, 10.0f, 200.0f);
		ortho_size = std::clamp(ortho_size, 0.2f, 5.0f);
		for (float& component : scale) component = std::clamp(component, 0.05f, 5.0f);
		const float t = anim_time;
		const glm::vec3 traj_pos(
			traj_radius * std::sin(traj_freq_x * t),
			traj_height * std::sin(traj_freq_y * t) * 0.5f,
			traj_radius * std::sin(traj_freq_z * t)
		);
		const float anim_rot_x = std::sin(0.7f * t) * traj_rot_amp;
		const float anim_rot_y = 45.0f * t;
		const float anim_rot_z = std::cos(1.1f * t) * (traj_rot_amp * 0.5f);
		// матрицы - общий сбор!
		glm::mat4 model(1.0f);
		model = glm::translate(model, glm::vec3(pos[0], pos[1], pos[2]));
		model = glm::translate(model, traj_pos); // смещение вдоль траектории
		model = glm::rotate(model, glm::radians(rot[0] + anim_rot_x), glm::vec3(1, 0, 0));
		model = glm::rotate(model, glm::radians(rot[1] + anim_rot_y), glm::vec3(0, 1, 0));
		model = glm::rotate(model, glm::radians(rot[2] + anim_rot_z), glm::vec3(0, 0, 1));
		model = glm::scale(model, glm::vec3(scale[0], scale[1], scale[2]));
		const glm::vec3 forward = cameraForward();
		const glm::mat4 view = glm::lookAtRH(camera_position, camera_position + forward, cameraUp());
		auto& ctx = graphics::internal::context;
		float aspect = 1.0f;
		if (ctx.swapchain_extent.height > 0) {
			aspect = static_cast<float>(ctx.swapchain_extent.width) / static_cast<float>(ctx.swapchain_extent.height);
		}
		glm::mat4 proj;
		if (use_ortho) {
			proj = glm::orthoRH_ZO(-ortho_size * aspect, ortho_size * aspect,
							  -ortho_size,          ortho_size,
							  near_plane,           far_plane);
		} else {
			proj = glm::perspectiveRH_ZO(glm::radians(fov_deg), aspect, near_plane, far_plane);
		}
		proj[1][1] *= -1.0f;
		g_scene.view_projection = proj * view;
		g_scene.camera_position = glm::vec4(camera_position, use_ortho ? 1.0f : 0.0f);
		g_scene.camera_forward = glm::vec4(forward, 0.0f);
		g_scene.ambient = ambient;
		const glm::vec3 sun_direction = glm::dot(directional_direction, directional_direction) > 1e-8f
			? glm::normalize(directional_direction) : glm::vec3(0.0f, -1.0f, 0.0f);
		g_scene.directional_direction = glm::vec4(sun_direction, 0.0f);
		g_scene.directional_color = directional_color;
		const glm::vec3 light_target(0.0f, -0.5f, 0.0f);
		const glm::vec3 light_up = std::abs(sun_direction.y) > 0.99f
			? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
		const glm::mat4 light_view = glm::lookAtRH(light_target - sun_direction * 30.0f, light_target, light_up);
		glm::mat4 light_projection = glm::orthoRH_ZO(-shadow_half_extent, shadow_half_extent,
			-shadow_half_extent, shadow_half_extent, 0.1f, 80.0f);
		light_projection[1][1] *= -1.0f;
		g_scene.light_view_projection = light_projection * light_view;
		g_scene.shadow_parameters.x = shadows_enabled ? 1.0f : 0.0f;
		g_model.model = model;
		g_model.normal_matrix = glm::transpose(glm::inverse(model));
		g_model.albedo = glm::vec4(tint[0], tint[1], tint[2], tint[3]);
		g_model.specular_shininess = glm::vec4(specular[0], specular[1], specular[2], shininess);
		g_model.parameters.x = use_vertex_colors ? 1.0f : 0.0f;
		g_floor = ico::ModelData{};
		g_floor.specular_shininess = glm::vec4(0.05f, 0.05f, 0.05f, 16.0f);
		g_floor.parameters.y = 1.0f;
		g_wall = ico::ModelData{};
		g_wall.albedo = glm::vec4(0.72f, 0.60f, 0.46f, 1.0f);
		g_wall.specular_shininess = glm::vec4(0.03f, 0.03f, 0.03f, 16.0f);
		g_wall.parameters.y = 2.0f;
		gpu_spot_lights.clear();
		gpu_spot_lights.reserve(spot_lights.size());
		for (const auto& spot : spot_lights) {
			auto light = spot.light;
			light.cone = glm::vec4(std::cos(glm::radians(spot.inner_angle)),
				std::cos(glm::radians(spot.outer_angle)), 0, 0);
			gpu_spot_lights.push_back(light);
		}
	}

	void render(const graphics::internal::FrameData& fd) {
		auto& ctx = graphics::internal::context;
		VkCommandBuffer cb = fd.command_buffer;
		vkResetCommandBuffer(cb, 0);
		const std::array models{g_model, g_floor, g_wall};
		buffers_ok = ico::updateBuffers(g_scene, models, point_lights, gpu_spot_lights);
		VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vkBeginCommandBuffer(cb, &begin);
		if (buffers_ok) ico::drawShadowMap(cb, current_texture_index, shadow_depth_bias, shadow_slope_bias);
		VkClearValue clears[2]{};
		clears[0].color        = {{ 0.08f, 0.09f, 0.12f, 1.0f }};
		clears[1].depthStencil = { 1.0f, 0 };
		VkRenderPassBeginInfo rp{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
		rp.renderPass      = ctx.render_pass;
		rp.framebuffer     = fd.framebuffer;
		rp.renderArea      = { { 0, 0 }, ctx.swapchain_extent };
		rp.clearValueCount = 2;
		rp.pClearValues    = clears;
		vkCmdBeginRenderPass(cb, &rp, VK_SUBPASS_CONTENTS_INLINE);
		VkViewport vp{
			0.0f, 0.0f,
			static_cast<float>(ctx.swapchain_extent.width),
			static_cast<float>(ctx.swapchain_extent.height),
			0.0f, 1.0f
		};
		vkCmdSetViewport(cb, 0, 1, &vp);
		VkRect2D sc{ { 0, 0 }, ctx.swapchain_extent };
		vkCmdSetScissor(cb, 0, 1, &sc);
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ico::pipeline());
		if (buffers_ok) {
			ico::drawScene(cb, current_texture_index, anim_time, use_non_trivial);
		}
		if (show_light_helpers) {
			std::vector<ico::DebugDrawCmd> debug_cmds;
			const glm::mat4 vp = g_scene.view_projection;
			// точечные
			for (const auto& p : point_lights) {
				glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(p.position));
				m = glm::scale(m, glm::vec3(0.15f)); // Размер кубика
				glm::vec4 color = p.color_intensity; color.a = 1.0f;
				debug_cmds.push_back({ vp * m, color, false });
			}
			// Прожекторные
			for (const auto& s : spot_lights) {
				glm::vec3 pos(s.light.position.x, s.light.position.y, s.light.position.z);
				glm::vec3 dir = glm::normalize(glm::vec3(s.light.direction));
				glm::mat4 m_pos = glm::translate(glm::mat4(1.0f), pos);
				m_pos = glm::scale(m_pos, glm::vec3(0.15f));
				glm::vec4 color = s.light.color_intensity; color.a = 1.0f;
				debug_cmds.push_back({ vp * m_pos, color, false });
				glm::mat4 m_cone = glm::translate(glm::mat4(1.0f), pos);
				glm::mat4 rot = glm::lookAt(pos, pos + dir, glm::vec3(0, 1, 0));
				rot[3] = glm::vec4(0, 0, 0, 1); 
				m_cone = m_cone * rot;
				float radius = std::tan(glm::radians(s.outer_angle));
				float length = 1.5f;
				m_cone = glm::scale(m_cone, glm::vec3(radius * length, radius * length, length));
				debug_cmds.push_back({ vp * m_cone, glm::vec4(1.0f, 1.0f, 1.0f, 1.0f), true }); // true = линии
			}
			ico::drawDebug(cb, debug_cmds);
		}
		vkCmdEndRenderPass(cb);
		vkEndCommandBuffer(cb);
	}

}
