#pragma once

#include <cstdint>
#include <cstddef>
#include <span>
#include <vector>
#include <string>
#include <glm/glm.hpp>
#include <vulkan/vulkan_core.h>

namespace ico {

	struct alignas(16) SceneData {
		glm::mat4 view_projection{1.0f};
		glm::vec4 camera_position{};
		glm::vec4 camera_forward{};
		glm::vec4 ambient{};
		glm::vec4 directional_direction{};
		glm::vec4 directional_color{};
		glm::uvec4 light_counts{};
		glm::mat4 light_view_projection{1.0f};
		glm::vec4 shadow_parameters{1.0f, 0.0f, 0.0f, 0.0f};
	};

	struct alignas(16) ModelData {
		glm::mat4 model{1.0f};
		glm::mat4 normal_matrix{1.0f};
		glm::vec4 albedo{1.0f};
		glm::vec4 specular_shininess{1.0f, 1.0f, 1.0f, 32.0f};
		glm::vec4 parameters{};
	};
	static_assert(offsetof(SceneData, light_view_projection) == 160);
	static_assert(offsetof(SceneData, shadow_parameters) == 224);
	static_assert(sizeof(SceneData) == 240);
	static_assert(sizeof(ModelData) == 176);

	struct alignas(16) PointLight {
		glm::vec4 position{2.0f, 2.0f, 2.0f, 0.0f};
		glm::vec4 color_intensity{1.0f, 1.0f, 1.0f, 8.0f};
	};

	struct alignas(16) SpotLight {
		glm::vec4 position{0.0f, 0.0f, 3.0f, 0.0f};
		glm::vec4 direction{0.0f, 0.0f, -1.0f, 0.0f};
		glm::vec4 color_intensity{1.0f, 1.0f, 1.0f, 12.0f};
		glm::vec4 cone{};
	};

	struct DebugDrawCmd {
		glm::mat4 mvp;
		glm::vec4 color;
		bool is_lines;
	};

	struct PushConstants {
		float time;
		uint32_t non_trivial;
	};

	bool init();
	void destroy();
	bool updateBuffers(const SceneData& scene, std::span<const ModelData> models,
					   std::span<const PointLight> points, std::span<const SpotLight> spots);
	void drawScene(VkCommandBuffer cb, uint32_t texture_index, float time, bool use_non_trivial);
	void drawShadowMap(VkCommandBuffer cb, uint32_t texture_index, float depth_bias, float slope_bias);
	inline constexpr uint32_t SHADOW_MAP_SIZE = 2048;

	void drawDebug(VkCommandBuffer cb, std::span<const DebugDrawCmd> cmds);

	size_t getTextureCount();
	std::string getTextureName(size_t index);
	VkDescriptorSet getModelDescriptorSet(uint32_t index);
	size_t maxPointLights();
	size_t maxSpotLights();
	VkPipeline       pipeline();
	VkPipelineLayout pipelineLayout();
	VkDescriptorSet  sceneDescriptorSet();
	VkBuffer         vertexBuffer();
	VkBuffer         indexBuffer();
	uint32_t         indexCount();

}
