#pragma once

#include <array>
#include <cstdint>
#include <cmath>
#include <glm/glm.hpp>

namespace ico {

	struct Vertex {
		float pos[3];
		float color[3];
		float normal[3];
		float uv[2];
	};
	inline constexpr float PHI = 1.6180339887f;
	inline constexpr float INV = 0.5257311121f;
	inline Vertex makeVertex(float x, float y, float z) {
		const float nx = x * INV;
		const float ny = y * INV;
		const float nz = z * INV;
		const float u = 0.5f + std::atan2(nz, nx) / (2.0f * 3.14159265f);
		const float v = 0.5f - std::asin(ny) / 3.14159265f;
		return Vertex{
	        { nx, ny, nz },
			{ (nx + 1.0f) * 0.5f, (ny + 1.0f) * 0.5f, (nz + 1.0f) * 0.5f },
			{ 0.0f, 0.0f, 0.0f },
			{ u, v }
		};
	}
	// 12
	inline const std::array<Vertex, 12> base_vertices = {{
		makeVertex(-1.0f,  PHI,  0.0f),
		makeVertex( 1.0f,  PHI,  0.0f),
		makeVertex(-1.0f, -PHI,  0.0f),
		makeVertex( 1.0f, -PHI,  0.0f),
		makeVertex( 0.0f, -1.0f,  PHI),
		makeVertex( 0.0f,  1.0f,  PHI),
		makeVertex( 0.0f, -1.0f, -PHI),
		makeVertex( 0.0f,  1.0f, -PHI),
		makeVertex( PHI,  0.0f, -1.0f),
		makeVertex( PHI,  0.0f,  1.0f),
		makeVertex(-PHI,  0.0f, -1.0f),
		makeVertex(-PHI,  0.0f,  1.0f),
	}};
	inline constexpr std::array<uint16_t, 60> indices = {{
		0, 11,  5,   0,  5,  1,   0,  1,  7,   0,  7, 10,   0, 10, 11,
		1,  5,  9,   5, 11,  4,  11, 10,  2,  10,  7,  6,   7,  1,  8,
		3,  9,  4,   3,  4,  2,   3,  2,  6,   3,  6,  8,   3,  8,  9,
		4,  9,  5,   2,  4, 11,   6,  2, 10,   8,  6,  7,   9,  8,  1,
   }};

	inline const std::array<Vertex, 12> vertices = [] {
		auto result = base_vertices;
		std::array<glm::vec3, 12> normals{};
		for (size_t i = 0; i < indices.size(); i += 3) {
			const auto a = indices[i], b = indices[i + 1], c = indices[i + 2];
			const auto position = [&result](uint16_t index) {
				const auto& p = result[index].pos;
				return glm::vec3(p[0], p[1], p[2]);
			};
			const glm::vec3 normal = glm::cross(position(b) - position(a), position(c) - position(a));
			normals[a] += normal;
			normals[b] += normal;
			normals[c] += normal;
		}
		for (size_t i = 0; i < result.size(); ++i) {
			const glm::vec3 n = glm::normalize(normals[i]);
			result[i].normal[0] = n.x;
			result[i].normal[1] = n.y;
			result[i].normal[2] = n.z;
		}
		return result;
	}();

	inline constexpr std::array<Vertex, 4> floor_vertices = {{
		{{-6.0f, -1.75f, -6.0f}, {1, 1, 1}, {0, 1, 0}, {0, 0}},
		{{ 6.0f, -1.75f, -6.0f}, {1, 1, 1}, {0, 1, 0}, {12, 0}},
		{{ 6.0f, -1.75f,  6.0f}, {1, 1, 1}, {0, 1, 0}, {12, 12}},
		{{-6.0f, -1.75f,  6.0f}, {1, 1, 1}, {0, 1, 0}, {0, 12}},
	}};
	inline constexpr std::array<uint16_t, 6> floor_indices = {{0, 2, 1, 0, 3, 2}};

	inline constexpr std::array<Vertex, 4> wall_vertices = {{
		{{-6.0f, -1.75f, -6.0f}, {1, 1, 1}, {0, 0, 1}, {0, 0}},
		{{ 6.0f, -1.75f, -6.0f}, {1, 1, 1}, {0, 0, 1}, {12, 0}},
		{{ 6.0f,  4.25f, -6.0f}, {1, 1, 1}, {0, 0, 1}, {12, 6}},
		{{-6.0f,  4.25f, -6.0f}, {1, 1, 1}, {0, 0, 1}, {0, 6}},
	}};
	inline constexpr std::array<uint16_t, 6> wall_indices = {{0, 1, 2, 0, 2, 3}};

}
