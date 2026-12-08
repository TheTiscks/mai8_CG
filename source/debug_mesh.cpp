#pragma once

#include <vector>
#include <glm/glm.hpp>
#include <cmath>

struct DebugVertex {
    glm::vec3 pos;
};

// для точечных и прожект
inline std::vector<DebugVertex> cube_vertices = {
    {{-0.5f, -0.5f, -0.5f}}, {{ 0.5f, -0.5f, -0.5f}}, {{ 0.5f,  0.5f, -0.5f}}, {{-0.5f,  0.5f, -0.5f}},
    {{-0.5f, -0.5f,  0.5f}}, {{ 0.5f, -0.5f,  0.5f}}, {{ 0.5f,  0.5f,  0.5f}}, {{-0.5f,  0.5f,  0.5f}}
};
inline std::vector<uint32_t> cube_indices = {
    0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4, 0, 1, 5, 5, 4, 0,
    3, 2, 6, 6, 7, 3, 1, 2, 6, 6, 5, 1, 0, 3, 7, 7, 4, 0
};

// для направления прожектора
inline constexpr int CONE_SEGMENTS = 16;
inline std::vector<DebugVertex> cone_vertices;
inline std::vector<uint32_t> cone_indices;
inline void init_cone() {
    cone_vertices.push_back({ {0.0f, 0.0f, 0.0f} });
    for (int i = 0; i < CONE_SEGMENTS; ++i) {
        float angle = (float)i / CONE_SEGMENTS * 2.0f * 3.14159265f;
        cone_vertices.push_back({ {std::cos(angle), std::sin(angle), -1.0f} });
    }
    cone_vertices.push_back({ {std::cos(0.0f), std::sin(0.0f), -1.0f} });
    for (int i = 1; i <= CONE_SEGMENTS; ++i) {
        cone_indices.push_back(0); cone_indices.push_back(i);
        cone_indices.push_back(i); cone_indices.push_back(i + 1);
    }
}