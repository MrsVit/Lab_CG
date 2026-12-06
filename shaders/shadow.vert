#version 450

// ЛР4: вершинный шейдер конвейера, который рисует карту теней (вид "из источника света").
// Фрагментного шейдера у этого конвейера нет: цвет не нужен, глубину GPU запишет сам.

// Из вершины нужна только позиция
layout(location = 0) in vec3 inPos;

// Набор 0, binding 0: вместо буфера сцены привязан маленький буфер с одной матрицей
// "проекция * вид" источника света
layout(std140, set = 0, binding = 0) uniform ShadowUniforms {
    mat4 shadow_projection;
};

// Набор 1, binding 0: тот же динамический буфер моделей, что и в основном конвейере.
// Здесь описана только первая матрица (model), остальное содержимое блока шейдеру не нужно.
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
};

void main() {
    gl_Position = shadow_projection * model * vec4(inPos, 1.0);
}
