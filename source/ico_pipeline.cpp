#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "ico_pipeline.hpp"
#include "ico_mesh.hpp"
#include "graphics_internal.hpp"

#include <cstddef>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>

namespace ico {

namespace {

VkPipelineLayout       s_pipeline_layout        = VK_NULL_HANDLE;
VkPipeline             s_pipeline               = VK_NULL_HANDLE;
VkPipeline             s_shadow_pipeline        = VK_NULL_HANDLE;
VkImage                s_shadow_image           = VK_NULL_HANDLE;
VmaAllocation          s_shadow_allocation      = VK_NULL_HANDLE;
VkImageView            s_shadow_view            = VK_NULL_HANDLE;
VkSampler              s_shadow_sampler         = VK_NULL_HANDLE;
VkFormat               s_shadow_format          = VK_FORMAT_UNDEFINED;
bool                   s_shadow_initialized     = false;
VkDescriptorSetLayout  s_descriptor_set_layouts[2]{};
VkDescriptorPool       s_descriptor_pool        = VK_NULL_HANDLE;

VkDescriptorSet        s_scene_descriptor_set   = VK_NULL_HANDLE;
std::vector<VkDescriptorSet> s_model_descriptor_sets;

VkBuffer      s_vertex_buffer  = VK_NULL_HANDLE; VmaAllocation s_vertex_alloc   = VK_NULL_HANDLE;
VkBuffer      s_index_buffer   = VK_NULL_HANDLE; VmaAllocation s_index_alloc    = VK_NULL_HANDLE;

VkDeviceSize s_model_ubo_alignment = 0;
VkBuffer s_model_dynamic_ubo = VK_NULL_HANDLE; VmaAllocation s_model_dynamic_ubo_alloc = VK_NULL_HANDLE;
void* s_model_dynamic_ubo_mapped = nullptr;
constexpr uint32_t MAX_MODELS = 4;

struct Texture { VkImage image; VkImageView view; VmaAllocation allocation; std::string path; };
std::vector<Texture> s_textures;
VkSampler s_sampler = VK_NULL_HANDLE;

VkPipelineLayout s_debug_pipeline_layout = VK_NULL_HANDLE;
VkPipeline s_debug_pipeline_tri = VK_NULL_HANDLE;
VkPipeline s_debug_pipeline_lines = VK_NULL_HANDLE;
struct DebugVertex { float pos[3]; };
VkBuffer s_cube_vb = VK_NULL_HANDLE; VmaAllocation s_cube_vb_alloc = VK_NULL_HANDLE;
VkBuffer s_cube_ib = VK_NULL_HANDLE; VmaAllocation s_cube_ib_alloc = VK_NULL_HANDLE;
uint32_t s_cube_idx_count = 0;
VkBuffer s_cone_vb = VK_NULL_HANDLE; VmaAllocation s_cone_vb_alloc = VK_NULL_HANDLE;
VkBuffer s_cone_ib = VK_NULL_HANDLE; VmaAllocation s_cone_ib_alloc = VK_NULL_HANDLE;
uint32_t s_cone_idx_count = 0;

struct MappedBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
	VkDeviceSize size = 0;
};

MappedBuffer s_scene, s_points, s_spots;

void destroyBuffer(MappedBuffer& buffer) {
	if (buffer.buffer) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = {};
}
VkDeviceSize s_max_storage_range = 0;

std::vector<char> readFile(const char* path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file.is_open()) return {};
	size_t size = static_cast<size_t>(file.tellg());
	std::vector<char> buffer(size);
	file.seekg(0); file.read(buffer.data(), static_cast<std::streamsize>(size));
	return buffer;
}
VkShaderModule createShaderModule(const std::vector<char>& code) {
	if (code.empty() || code.size() % sizeof(uint32_t) != 0) return VK_NULL_HANDLE;
	VkShaderModuleCreateInfo ci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	ci.codeSize = code.size(); ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
	VkShaderModule mod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &ci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
	return mod;
}

bool createShadowMap() {
	auto& ctx = graphics::internal::context;
	for (VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
		VkFormatProperties3 properties3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
		VkFormatProperties2 properties2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
		properties2.pNext = &properties3;
		vkGetPhysicalDeviceFormatProperties2(ctx.physical_device, format, &properties2);
		const VkFormatFeatureFlags2 required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
			VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
		if ((properties3.optimalTilingFeatures & required) == required) {
			s_shadow_format = format;
			break;
		}
	}
	if (s_shadow_format == VK_FORMAT_UNDEFINED) return false;
	VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
	image.imageType = VK_IMAGE_TYPE_2D;
	image.format = s_shadow_format;
	image.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1};
	image.mipLevels = image.arrayLayers = 1;
	image.samples = VK_SAMPLE_COUNT_1_BIT;
	image.tiling = VK_IMAGE_TILING_OPTIMAL;
	image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo allocation{};
	allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (vmaCreateImage(ctx.allocator, &image, &allocation, &s_shadow_image, &s_shadow_allocation, nullptr) != VK_SUCCESS) return false;
	VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
	view.image = s_shadow_image;
	view.viewType = VK_IMAGE_VIEW_TYPE_2D;
	view.format = s_shadow_format;
	view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
	if (vkCreateImageView(ctx.device, &view, nullptr, &s_shadow_view) != VK_SUCCESS) return false;
	VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
	sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
	sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
	sampler.compareEnable = VK_TRUE;
	sampler.compareOp = VK_COMPARE_OP_LESS;
	return vkCreateSampler(ctx.device, &sampler, nullptr, &s_shadow_sampler) == VK_SUCCESS;
}
bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VmaMemoryUsage memUsage, VkBuffer* out_buffer, VmaAllocation* out_alloc, void** out_mapped = nullptr) {
	VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ai{}; ai.usage = memUsage;
	if (out_mapped) ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo info{};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &bi, &ai, out_buffer, out_alloc, &info) != VK_SUCCESS) return false;
	if (out_mapped) *out_mapped = info.pMappedData;
	return true;
}
bool createMappedBuffer(MappedBuffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage) {
	if (!createBuffer(size, usage, VMA_MEMORY_USAGE_AUTO, &buffer.buffer, &buffer.allocation, &buffer.mapped)) return false;
	buffer.size = size;
	return true;
}
void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
	auto& ctx = graphics::internal::context;
	VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; poolInfo.queueFamilyIndex = ctx.graphics_queue_index;
	VkCommandPool pool; vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &pool);
	VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	allocInfo.commandPool = pool; allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; allocInfo.commandBufferCount = 1;
	VkCommandBuffer cb; vkAllocateCommandBuffers(ctx.device, &allocInfo, &cb);
	VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cb, &beginInfo);
	VkBufferCopy copyRegion{}; copyRegion.size = size;
	vkCmdCopyBuffer(cb, src, dst, 1, &copyRegion);
	vkEndCommandBuffer(cb);
	VkSubmitInfo submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO }; submitInfo.commandBufferCount = 1; submitInfo.pCommandBuffers = &cb;
	vkQueueSubmit(ctx.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE); vkQueueWaitIdle(ctx.graphics_queue);
	vkDestroyCommandPool(ctx.device, pool, nullptr);
}
Texture createTexture(const std::string& path) {
	Texture tex{};
	tex.path = path;
	int texWidth, texHeight, texChannels;
	stbi_uc* pixels = stbi_load(path.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
	if (!pixels) throw std::runtime_error("Failed to load texture: " + path);
	VkDeviceSize imageSize = texWidth * texHeight * 4;
	auto& ctx = graphics::internal::context;

	VkBuffer stagingBuffer; VmaAllocation stagingAlloc; void* mapped;
	createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, &stagingBuffer, &stagingAlloc, &mapped);
	std::memcpy(mapped, pixels, imageSize);
	vmaFlushAllocation(ctx.allocator, stagingAlloc, 0, VK_WHOLE_SIZE);
	stbi_image_free(pixels);

	VkImageCreateInfo imageInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	imageInfo.imageType = VK_IMAGE_TYPE_2D; imageInfo.extent.width = texWidth; imageInfo.extent.height = texHeight; imageInfo.extent.depth = 1;
	imageInfo.mipLevels = 1; imageInfo.arrayLayers = 1;
	imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB; imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	imageInfo.samples = VK_SAMPLE_COUNT_1_BIT; imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo allocInfo{}; allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
	vmaCreateImage(ctx.allocator, &imageInfo, &allocInfo, &tex.image, &tex.allocation, nullptr);

	VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; poolInfo.queueFamilyIndex = ctx.graphics_queue_index;
	VkCommandPool pool; vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &pool);
	VkCommandBufferAllocateInfo cbAllocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; cbAllocInfo.commandPool = pool; cbAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbAllocInfo.commandBufferCount = 1;
	VkCommandBuffer cb; vkAllocateCommandBuffers(ctx.device, &cbAllocInfo, &cb);
	VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cb, &beginInfo);

	VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
	barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = tex.image; barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; barrier.subresourceRange.levelCount = 1; barrier.subresourceRange.layerCount = 1;
	barrier.srcAccessMask = 0; barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	VkBufferImageCopy region{}; region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.layerCount = 1; region.imageExtent = { (uint32_t)texWidth, (uint32_t)texHeight, 1 };
	vkCmdCopyBufferToImage(cb, stagingBuffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	vkEndCommandBuffer(cb);
	VkSubmitInfo submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO }; submitInfo.commandBufferCount = 1; submitInfo.pCommandBuffers = &cb;
	vkQueueSubmit(ctx.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE); vkQueueWaitIdle(ctx.graphics_queue);
	vkDestroyCommandPool(ctx.device, pool, nullptr);
	vmaDestroyBuffer(ctx.allocator, stagingBuffer, stagingAlloc);

	VkImageViewCreateInfo viewInfo{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	viewInfo.image = tex.image; viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D; viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
	viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; viewInfo.subresourceRange.levelCount = 1; viewInfo.subresourceRange.layerCount = 1;
	vkCreateImageView(ctx.device, &viewInfo, nullptr, &tex.view);
	return tex;
}

bool upload(const MappedBuffer& buffer, const void* data, size_t size) {
	if (size == 0) return true;
	std::memcpy(buffer.mapped, data, size);
	return vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0, size) == VK_SUCCESS;
}
void writeDescriptor(uint32_t set, uint32_t binding, VkDescriptorType type, const MappedBuffer& buffer) {
	VkDescriptorBufferInfo info{buffer.buffer, 0, buffer.size};
	VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
	write.dstSet = s_scene_descriptor_set; write.dstBinding = binding; write.descriptorType = type; write.descriptorCount = 1; write.pBufferInfo = &info;
	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}
bool ensureStorage(MappedBuffer& buffer, size_t count, size_t stride, uint32_t binding) {
	if (count > s_max_storage_range / stride) return false;
	const VkDeviceSize required = std::max(size_t{1}, count) * stride;
	if (required <= buffer.size) return true;
	MappedBuffer replacement;
	const VkDeviceSize size = std::min(s_max_storage_range, std::max(required, buffer.size * 2));
	if (!createMappedBuffer(replacement, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
	destroyBuffer(buffer); buffer = replacement;
	writeDescriptor(0, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffer);
	return true;
}

VkPipeline createDebugPipeline(VkPrimitiveTopology topology, VkShaderModule vert, VkShaderModule frag) {
	VkPipelineShaderStageCreateInfo stages[2]{};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = vert;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = frag;
	stages[1].pName = "main";

	VkVertexInputBindingDescription bind{};
	bind.binding = 0;
	bind.stride = sizeof(DebugVertex);
	bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	VkVertexInputAttributeDescription attr{};
	attr.location = 0;
	attr.binding = 0;
	attr.format = VK_FORMAT_R32G32B32_SFLOAT;
	attr.offset = offsetof(DebugVertex, pos);

	VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	vi.vertexBindingDescriptionCount = 1;
	vi.pVertexBindingDescriptions = &bind;
	vi.vertexAttributeDescriptionCount = 1;
	vi.pVertexAttributeDescriptions = &attr;
	VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
	ia.topology = topology;
	ia.primitiveRestartEnable = VK_FALSE;
	VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
	vp.viewportCount = 1;
	vp.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rast{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
	rast.polygonMode = VK_POLYGON_MODE_FILL;
	rast.cullMode = VK_CULL_MODE_NONE;
	rast.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rast.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
	ds.depthTestEnable = VK_TRUE;
	ds.depthWriteEnable = VK_FALSE; // Не портим сцену
	ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
	VkPipelineColorBlendAttachmentState cba{};
	cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	cba.blendEnable = VK_FALSE;
	VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = 1;
	cb.pAttachments = &cba;
	VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dsc{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	dsc.dynamicStateCount = 2;
	dsc.pDynamicStates = dyn;
	VkGraphicsPipelineCreateInfo ci{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	ci.stageCount = 2;
	ci.pStages = stages;
	ci.pVertexInputState = &vi;
	ci.pInputAssemblyState = &ia;
	ci.pViewportState = &vp;
	ci.pRasterizationState = &rast;
	ci.pMultisampleState = &ms;
	ci.pDepthStencilState = &ds;
	ci.pColorBlendState = &cb;
	ci.pDynamicState = &dsc;
	ci.layout = s_debug_pipeline_layout;
	ci.renderPass = graphics::internal::context.render_pass;
	ci.subpass = 0;
	VkPipeline pipeline = VK_NULL_HANDLE;
	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create debug pipeline\n";
	}
	return pipeline;
}

}

bool init() {
	auto& ctx = graphics::internal::context;
	VkPhysicalDeviceProperties properties{}; vkGetPhysicalDeviceProperties(ctx.physical_device, &properties);
	s_max_storage_range = properties.limits.maxStorageBufferRange;
	s_model_ubo_alignment = properties.limits.minUniformBufferOffsetAlignment;
	if (s_model_ubo_alignment == 0) s_model_ubo_alignment = 256;
	auto fail = [](const char* what) { std::cerr << "ico::init failed: " << what << '\n'; destroy(); return false; };

	{
		std::vector<Vertex> scene_vertices(vertices.begin(), vertices.end());
		scene_vertices.insert(scene_vertices.end(), floor_vertices.begin(), floor_vertices.end());
		scene_vertices.insert(scene_vertices.end(), wall_vertices.begin(), wall_vertices.end());
		std::vector<uint16_t> scene_indices(indices.begin(), indices.end());
		scene_indices.insert(scene_indices.end(), floor_indices.begin(), floor_indices.end());
		scene_indices.insert(scene_indices.end(), wall_indices.begin(), wall_indices.end());
		VkDeviceSize v_size = scene_vertices.size() * sizeof(Vertex);
		VkDeviceSize i_size = scene_indices.size() * sizeof(uint16_t);
		VkBuffer staging_v, staging_i; VmaAllocation staging_v_alloc, staging_i_alloc; void *mv, *mi;
		createBuffer(v_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, &staging_v, &staging_v_alloc, &mv);
		createBuffer(i_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, &staging_i, &staging_i_alloc, &mi);
		std::memcpy(mv, scene_vertices.data(), v_size); std::memcpy(mi, scene_indices.data(), i_size);
		vmaFlushAllocation(ctx.allocator, staging_v_alloc, 0, VK_WHOLE_SIZE); vmaFlushAllocation(ctx.allocator, staging_i_alloc, 0, VK_WHOLE_SIZE);

		createBuffer(v_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_vertex_buffer, &s_vertex_alloc);
		createBuffer(i_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_index_buffer, &s_index_alloc);
		copyBuffer(staging_v, s_vertex_buffer, v_size); copyBuffer(staging_i, s_index_buffer, i_size);
		vmaDestroyBuffer(ctx.allocator, staging_v, staging_v_alloc); vmaDestroyBuffer(ctx.allocator, staging_i, staging_i_alloc);
	}

	createBuffer(sizeof(SceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_scene.buffer, &s_scene.allocation, &s_scene.mapped); s_scene.size = sizeof(SceneData);
	constexpr size_t MAX_POINTS = 32;
	constexpr size_t MAX_SPOTS = 32;
	createBuffer(sizeof(PointLight) * MAX_POINTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_points.buffer, &s_points.allocation, &s_points.mapped); s_points.size = sizeof(PointLight) * MAX_POINTS;
	createBuffer(sizeof(SpotLight) * MAX_SPOTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_spots.buffer, &s_spots.allocation, &s_spots.mapped); s_spots.size = sizeof(SpotLight) * MAX_SPOTS;
	VkDeviceSize model_stride = (sizeof(ModelData) + s_model_ubo_alignment - 1) & ~(s_model_ubo_alignment - 1);
	VkDeviceSize dynamic_ubo_size = MAX_MODELS * model_stride;
	createBuffer(dynamic_ubo_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_model_dynamic_ubo, &s_model_dynamic_ubo_alloc, &s_model_dynamic_ubo_mapped);

	try {
		s_textures.push_back(createTexture("texture0.jpg"));
		s_textures.push_back(createTexture("texture1.jpg"));
	} catch (...) { return fail("Failed to load textures. Put texture0.jpg/texture1.jpg in root!"); }

	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_LINEAR; samplerInfo.minFilter = VK_FILTER_LINEAR;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT; samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT; samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.anisotropyEnable = VK_TRUE; samplerInfo.maxAnisotropy = properties.limits.maxSamplerAnisotropy;
	samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK; samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable = VK_FALSE; samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
	vkCreateSampler(ctx.device, &samplerInfo, nullptr, &s_sampler);
	if (!createShadowMap()) return fail("Could not create sampled shadow depth image and comparison sampler");

	{
		VkDescriptorSetLayoutBinding bindings[4]{};
		bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
		bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr};
		bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr};
		bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
		VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; ci.bindingCount = 4; ci.pBindings = bindings;
		vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &s_descriptor_set_layouts[0]);

		VkDescriptorSetLayoutBinding modelBindings[2]{};
		modelBindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
		modelBindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
		ci.bindingCount = 2; ci.pBindings = modelBindings;
		vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &s_descriptor_set_layouts[1]);
	}
	{
		VkDescriptorPoolSize sizes[] = { {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, (uint32_t)s_textures.size()}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (uint32_t)s_textures.size() + 1} };
		VkDescriptorPoolCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		ci.maxSets = 1 + (uint32_t)s_textures.size(); ci.poolSizeCount = 4; ci.pPoolSizes = sizes;
		vkCreateDescriptorPool(ctx.device, &ci, nullptr, &s_descriptor_pool);
	}

	{
		VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		ai.descriptorPool = s_descriptor_pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &s_descriptor_set_layouts[0];
		vkAllocateDescriptorSets(ctx.device, &ai, &s_scene_descriptor_set);
		writeDescriptor(0, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, s_scene);
		writeDescriptor(0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, s_points);
		writeDescriptor(0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, s_spots);
		VkDescriptorImageInfo shadow_info{s_shadow_sampler, s_shadow_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
		VkWriteDescriptorSet shadow_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
		shadow_write.dstSet = s_scene_descriptor_set;
		shadow_write.dstBinding = 3;
		shadow_write.descriptorCount = 1;
		shadow_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		shadow_write.pImageInfo = &shadow_info;
		vkUpdateDescriptorSets(ctx.device, 1, &shadow_write, 0, nullptr);
	}
	s_model_descriptor_sets.resize(s_textures.size());
	for (size_t i = 0; i < s_textures.size(); ++i) {
		VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		ai.descriptorPool = s_descriptor_pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &s_descriptor_set_layouts[1];
		vkAllocateDescriptorSets(ctx.device, &ai, &s_model_descriptor_sets[i]);

		VkDescriptorBufferInfo bi_model{s_model_dynamic_ubo, 0, sizeof(ModelData)};
		VkDescriptorImageInfo ii_tex{s_sampler, s_textures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		VkWriteDescriptorSet w[2]{};
		w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s_model_descriptor_sets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_model, nullptr};
		w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s_model_descriptor_sets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_tex, nullptr, nullptr};
		vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
	}

	{
		auto vert_code = readFile("shaders/ico.vert.spv");
		auto frag_code = readFile("shaders/ico.frag.spv");
		VkShaderModule vert_mod = createShaderModule(vert_code); VkShaderModule frag_mod = createShaderModule(frag_code);
		if (!vert_mod || !frag_mod) {
			vkDestroyShaderModule(ctx.device, vert_mod, nullptr);
			vkDestroyShaderModule(ctx.device, frag_mod, nullptr);
			return fail("Could not load main shaders from shaders/*.spv");
		}
		VkPushConstantRange push_range{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants) };
		VkPipelineLayoutCreateInfo lci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		lci.setLayoutCount = 2; lci.pSetLayouts = s_descriptor_set_layouts; lci.pushConstantRangeCount = 1; lci.pPushConstantRanges = &push_range;
		vkCreatePipelineLayout(ctx.device, &lci, nullptr, &s_pipeline_layout);
		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr};
		stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr};
		VkVertexInputBindingDescription bind{0, sizeof(ico::Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
		VkVertexInputAttributeDescription attrs[4]{};
		attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ico::Vertex, pos)};
		attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ico::Vertex, color)};
		attrs[2] = {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ico::Vertex, normal)};
		attrs[3] = {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ico::Vertex, uv)};
		VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &bind; vi.vertexAttributeDescriptionCount = 4; vi.pVertexAttributeDescriptions = attrs;
		VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE };
		VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr };
		VkPipelineRasterizationStateCreateInfo rast{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0.0f, 0.0f, 0.0f, 1.0f };
		VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 1.0f, nullptr, VK_FALSE, VK_FALSE };
		VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, nullptr, 0, VK_TRUE, VK_TRUE, VK_COMPARE_OP_LESS, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f };
		VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF; cba.blendEnable = VK_FALSE;
		VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba, {0,0,0,0} };
		VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dsc{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn };
		VkGraphicsPipelineCreateInfo pci{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages, &vi, &ia, nullptr, &vp, &rast, &ms, &ds, &cb, &dsc, s_pipeline_layout, ctx.render_pass, 0, VK_NULL_HANDLE, -1 };
		VkResult main_result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &s_pipeline);
		vkDestroyShaderModule(ctx.device, vert_mod, nullptr); vkDestroyShaderModule(ctx.device, frag_mod, nullptr);
		if (main_result != VK_SUCCESS) return fail("Could not create main pipeline");

		VkShaderModule shadow_mod = createShaderModule(readFile("shaders/shadow.vert.spv"));
		if (!shadow_mod) return fail("Could not load shaders/shadow.vert.spv");
		VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
		rendering.depthAttachmentFormat = s_shadow_format;
		stages[0].module = shadow_mod;
		vi.vertexAttributeDescriptionCount = 1;
		rast.depthBiasEnable = VK_TRUE;
		VkDynamicState shadow_dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
		dsc.dynamicStateCount = 3;
		dsc.pDynamicStates = shadow_dynamic;
		cb.attachmentCount = 0;
		cb.pAttachments = nullptr;
		pci.pNext = &rendering;
		pci.stageCount = 1;
		pci.renderPass = VK_NULL_HANDLE;
		VkResult shadow_result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &s_shadow_pipeline);
		vkDestroyShaderModule(ctx.device, shadow_mod, nullptr);
		if (shadow_result != VK_SUCCESS) return fail("Could not create dynamic rendering shadow pipeline");
	}

	{
		// куб
		std::vector<DebugVertex> cube_v = {
			{{-0.5f, -0.5f, -0.5f}}, {{ 0.5f, -0.5f, -0.5f}}, {{ 0.5f,  0.5f, -0.5f}}, {{-0.5f,  0.5f, -0.5f}},
			{{-0.5f, -0.5f,  0.5f}}, {{ 0.5f, -0.5f,  0.5f}}, {{ 0.5f,  0.5f,  0.5f}}, {{-0.5f,  0.5f,  0.5f}}
		};
		std::vector<uint32_t> cube_i = {
			0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4, 0, 1, 5, 5, 4, 0,
			3, 2, 6, 6, 7, 3, 1, 2, 6, 6, 5, 1, 0, 3, 7, 7, 4, 0
		};
		s_cube_idx_count = static_cast<uint32_t>(cube_i.size());
		void* m_vb = nullptr; void* m_ib = nullptr;
		createBuffer(cube_v.size() * sizeof(DebugVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_cube_vb, &s_cube_vb_alloc, &m_vb);
		createBuffer(cube_i.size() * sizeof(uint32_t),   VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  VMA_MEMORY_USAGE_AUTO, &s_cube_ib, &s_cube_ib_alloc, &m_ib);
		std::memcpy(m_vb, cube_v.data(), cube_v.size() * sizeof(DebugVertex));
		std::memcpy(m_ib, cube_i.data(), cube_i.size() * sizeof(uint32_t));
		vmaFlushAllocation(ctx.allocator, s_cube_vb_alloc, 0, VK_WHOLE_SIZE);
		vmaFlushAllocation(ctx.allocator, s_cube_ib_alloc, 0, VK_WHOLE_SIZE);
		// конус
		std::vector<DebugVertex> cone_v;
		std::vector<uint32_t> cone_i;
		const int SEGMENTS = 16;
		cone_v.push_back({{0.0f, 0.0f, 0.0f}});
		for (int i = 0; i < SEGMENTS; ++i) {
			float angle = (float)i / SEGMENTS * 2.0f * 3.14159265f;
			cone_v.push_back({{std::cos(angle), std::sin(angle), -1.0f}});
		}
		cone_v.push_back({{std::cos(0.0f), std::sin(0.0f), -1.0f}});
		for (int i = 1; i <= SEGMENTS; ++i) {
			cone_i.push_back(0); cone_i.push_back(i);
			cone_i.push_back(i); cone_i.push_back(i + 1);
		}
		s_cone_idx_count = static_cast<uint32_t>(cone_i.size());
		m_vb = nullptr; m_ib = nullptr;
		createBuffer(cone_v.size() * sizeof(DebugVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, &s_cone_vb, &s_cone_vb_alloc, &m_vb);
		createBuffer(cone_i.size() * sizeof(uint32_t),   VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  VMA_MEMORY_USAGE_AUTO, &s_cone_ib, &s_cone_ib_alloc, &m_ib);
		std::memcpy(m_vb, cone_v.data(), cone_v.size() * sizeof(DebugVertex));
		std::memcpy(m_ib, cone_i.data(), cone_i.size() * sizeof(uint32_t));
		vmaFlushAllocation(ctx.allocator, s_cone_vb_alloc, 0, VK_WHOLE_SIZE);
		vmaFlushAllocation(ctx.allocator, s_cone_ib_alloc, 0, VK_WHOLE_SIZE);

		auto dbg_vert = readFile("shaders/debug.vert.spv");
		auto dbg_frag = readFile("shaders/debug.frag.spv");
		VkShaderModule dbg_v_mod = createShaderModule(dbg_vert);
		VkShaderModule dbg_f_mod = createShaderModule(dbg_frag);
		VkPushConstantRange push_range{};
		push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		push_range.offset = 0;
		push_range.size = sizeof(glm::mat4) + sizeof(glm::vec4);
		VkPipelineLayoutCreateInfo lci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		lci.pushConstantRangeCount = 1; lci.pPushConstantRanges = &push_range;
		vkCreatePipelineLayout(ctx.device, &lci, nullptr, &s_debug_pipeline_layout);
		s_debug_pipeline_tri = createDebugPipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, dbg_v_mod, dbg_f_mod);
		s_debug_pipeline_lines = createDebugPipeline(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, dbg_v_mod, dbg_f_mod);
		vkDestroyShaderModule(ctx.device, dbg_v_mod, nullptr);
		vkDestroyShaderModule(ctx.device, dbg_f_mod, nullptr);
	}

	return true;
}

void destroy() {
	auto& ctx = graphics::internal::context;
	if (ctx.device != VK_NULL_HANDLE) vkDeviceWaitIdle(ctx.device);
	if (s_pipeline) vkDestroyPipeline(ctx.device, s_pipeline, nullptr);
	if (s_shadow_pipeline) vkDestroyPipeline(ctx.device, s_shadow_pipeline, nullptr);
	if (s_pipeline_layout) vkDestroyPipelineLayout(ctx.device, s_pipeline_layout, nullptr);
	if (s_debug_pipeline_tri) vkDestroyPipeline(ctx.device, s_debug_pipeline_tri, nullptr);
	if (s_debug_pipeline_lines) vkDestroyPipeline(ctx.device, s_debug_pipeline_lines, nullptr);
	if (s_debug_pipeline_layout) vkDestroyPipelineLayout(ctx.device, s_debug_pipeline_layout, nullptr);
	if (s_descriptor_pool) vkDestroyDescriptorPool(ctx.device, s_descriptor_pool, nullptr);
	if (s_shadow_sampler) vkDestroySampler(ctx.device, s_shadow_sampler, nullptr);
	if (s_shadow_view) vkDestroyImageView(ctx.device, s_shadow_view, nullptr);
	if (s_shadow_image) vmaDestroyImage(ctx.allocator, s_shadow_image, s_shadow_allocation);
	for (auto& layout : s_descriptor_set_layouts) { if (layout) vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr); }
	destroyBuffer(s_scene); destroyBuffer(s_points); destroyBuffer(s_spots);
	if (s_model_dynamic_ubo) vmaDestroyBuffer(ctx.allocator, s_model_dynamic_ubo, s_model_dynamic_ubo_alloc);
	for (auto& tex : s_textures) { vkDestroyImageView(ctx.device, tex.view, nullptr); vmaDestroyImage(ctx.allocator, tex.image, tex.allocation); }
	if (s_sampler) vkDestroySampler(ctx.device, s_sampler, nullptr);
	if (s_cube_vb) vmaDestroyBuffer(ctx.allocator, s_cube_vb, s_cube_vb_alloc);
	if (s_cube_ib) vmaDestroyBuffer(ctx.allocator, s_cube_ib, s_cube_ib_alloc);
	if (s_cone_vb) vmaDestroyBuffer(ctx.allocator, s_cone_vb, s_cone_vb_alloc);
	if (s_cone_ib) vmaDestroyBuffer(ctx.allocator, s_cone_ib, s_cone_ib_alloc);
	if (s_index_buffer) vmaDestroyBuffer(ctx.allocator, s_index_buffer, s_index_alloc);
	if (s_vertex_buffer) vmaDestroyBuffer(ctx.allocator, s_vertex_buffer, s_vertex_alloc);
	s_pipeline = VK_NULL_HANDLE;
	s_shadow_pipeline = VK_NULL_HANDLE;
	s_shadow_sampler = VK_NULL_HANDLE;
	s_shadow_view = VK_NULL_HANDLE;
	s_shadow_image = VK_NULL_HANDLE;
	s_shadow_allocation = VK_NULL_HANDLE;
	s_shadow_format = VK_FORMAT_UNDEFINED;
	s_shadow_initialized = false;
	s_model_dynamic_ubo = VK_NULL_HANDLE;
	s_model_dynamic_ubo_mapped = nullptr;
	s_sampler = VK_NULL_HANDLE;
	s_textures.clear();
	s_pipeline_layout = VK_NULL_HANDLE;
	s_debug_pipeline_tri = VK_NULL_HANDLE;
	s_debug_pipeline_lines = VK_NULL_HANDLE;
	s_debug_pipeline_layout = VK_NULL_HANDLE;
	s_descriptor_pool = VK_NULL_HANDLE;
	s_descriptor_set_layouts[0] = s_descriptor_set_layouts[1] = VK_NULL_HANDLE;
	s_scene_descriptor_set = VK_NULL_HANDLE;
	s_model_descriptor_sets.clear();
	s_cube_vb = s_cube_ib = VK_NULL_HANDLE;
	s_cone_vb = s_cone_ib = VK_NULL_HANDLE;
	s_index_buffer = s_vertex_buffer = VK_NULL_HANDLE;
}

bool updateBuffers(const SceneData& scene, std::span<const ModelData> models, std::span<const PointLight> points, std::span<const SpotLight> spots) {
	if (models.size() != 3 || models.size() > MAX_MODELS) return false;
	if (!ensureStorage(s_points, points.size(), sizeof(PointLight), 1) ||
		!ensureStorage(s_spots, spots.size(), sizeof(SpotLight), 2)) return false;
	SceneData data = scene;
	data.light_counts = glm::uvec4(
		static_cast<uint32_t>(points.size()),
		static_cast<uint32_t>(spots.size()),
		0, 0);
	if (!upload(s_scene, &data, sizeof(data)) ||
		!upload(s_points, points.data(), points.size_bytes()) ||
		!upload(s_spots, spots.data(), spots.size_bytes())) return false;
	VkDeviceSize model_stride = (sizeof(ModelData) + s_model_ubo_alignment - 1) & ~(s_model_ubo_alignment - 1);
	for (size_t i = 0; i < models.size(); ++i) {
		char* dst = reinterpret_cast<char*>(s_model_dynamic_ubo_mapped) + i * model_stride;
		std::memcpy(dst, &models[i], sizeof(ModelData));
	}
	return vmaFlushAllocation(graphics::internal::context.allocator, s_model_dynamic_ubo_alloc, 0, VK_WHOLE_SIZE) == VK_SUCCESS;
}

void drawScene(VkCommandBuffer cb, uint32_t texture_index, float time, bool use_non_trivial) {
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pipeline_layout, 0, 1, &s_scene_descriptor_set, 0, nullptr);
	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &s_vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cb, s_index_buffer, 0, VK_INDEX_TYPE_UINT16);
	PushConstants pc{time, use_non_trivial ? 1u : 0u};
	vkCmdPushConstants(cb, s_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
	const uint32_t model_stride = static_cast<uint32_t>((sizeof(ModelData) + s_model_ubo_alignment - 1) & ~(s_model_ubo_alignment - 1));
	uint32_t dynamic_offset = 0;
	VkDescriptorSet model_set = getModelDescriptorSet(texture_index);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pipeline_layout, 1, 1, &model_set, 1, &dynamic_offset);
	vkCmdDrawIndexed(cb, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
	dynamic_offset = model_stride;
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pipeline_layout, 1, 1, &model_set, 1, &dynamic_offset);
	vkCmdDrawIndexed(cb, static_cast<uint32_t>(floor_indices.size()), 1,
		static_cast<uint32_t>(indices.size()), static_cast<int32_t>(vertices.size()), 0);
	dynamic_offset = 2 * model_stride;
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pipeline_layout, 1, 1, &model_set, 1, &dynamic_offset);
	vkCmdDrawIndexed(cb, static_cast<uint32_t>(wall_indices.size()), 1,
		static_cast<uint32_t>(indices.size() + floor_indices.size()),
		static_cast<int32_t>(vertices.size() + floor_vertices.size()), 0);
}

void drawShadowMap(VkCommandBuffer cb, uint32_t texture_index, float depth_bias, float slope_bias) {
	VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
	barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = s_shadow_image;
	barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
	barrier.oldLayout = s_shadow_initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
	barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	barrier.srcAccessMask = s_shadow_initialized ? VK_ACCESS_SHADER_READ_BIT : 0;
	barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	const VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	vkCmdPipelineBarrier(cb, s_shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
	depth.imageView = s_shadow_view;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	depth.clearValue.depthStencil = {1.0f, 0};
	VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
	rendering.renderArea = {{0, 0}, {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};
	rendering.layerCount = 1;
	rendering.pDepthAttachment = &depth;
	vkCmdBeginRendering(cb, &rendering);
	VkViewport viewport{0.0f, 0.0f, float(SHADOW_MAP_SIZE), float(SHADOW_MAP_SIZE), 0.0f, 1.0f};
	vkCmdSetViewport(cb, 0, 1, &viewport);
	vkCmdSetScissor(cb, 0, 1, &rendering.renderArea);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s_shadow_pipeline);
	vkCmdSetDepthBias(cb, depth_bias, 0.0f, slope_bias);
	drawScene(cb, texture_index, 0.0f, false);
	vkCmdEndRendering(cb);
	barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cb, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &barrier);
	s_shadow_initialized = true;
}

void drawDebug(VkCommandBuffer cb, std::span<const DebugDrawCmd> cmds) {
	if (cmds.empty()) return;
	VkDeviceSize offset = 0;
	struct PushData { glm::mat4 mvp; glm::vec4 color; };

	for (const auto& cmd : cmds) {
		VkPipeline pipe = cmd.is_lines ? s_debug_pipeline_lines : s_debug_pipeline_tri;
		VkBuffer vb = cmd.is_lines ? s_cone_vb : s_cube_vb;
		VkBuffer ib = cmd.is_lines ? s_cone_ib : s_cube_ib;
		uint32_t count = cmd.is_lines ? s_cone_idx_count : s_cube_idx_count;

		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
		vkCmdBindVertexBuffers(cb, 0, 1, &vb, &offset);
		vkCmdBindIndexBuffer(cb, ib, 0, VK_INDEX_TYPE_UINT32);

		PushData pc{ cmd.mvp, cmd.color };
		vkCmdPushConstants(cb, s_debug_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);

		vkCmdDrawIndexed(cb, count, 1, 0, 0, 0);
	}
}

size_t maxPointLights() { return static_cast<size_t>(s_max_storage_range / sizeof(PointLight)); }
size_t maxSpotLights() { return static_cast<size_t>(s_max_storage_range / sizeof(SpotLight)); }
VkPipeline       pipeline()       { return s_pipeline; }
VkPipelineLayout pipelineLayout() { return s_pipeline_layout; }
VkDescriptorSet  sceneDescriptorSet() { return s_scene_descriptor_set; }
VkDescriptorSet  getModelDescriptorSet(uint32_t index) { return s_model_descriptor_sets[index]; }
size_t getTextureCount() { return s_textures.size(); }
std::string getTextureName(size_t index) { return s_textures[index].path; }
VkBuffer         vertexBuffer()   { return s_vertex_buffer; }
VkBuffer         indexBuffer()    { return s_index_buffer; }
uint32_t         indexCount()     { return static_cast<uint32_t>(ico::indices.size()); }

}
