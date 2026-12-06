#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>
#include <limits>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <imgui.h>

#include "matrix.hpp"

namespace application {

namespace {

struct Vertex {
	float pos[3];
	float normal[3];
	float color[3];
	float uv[2];
};

struct SceneData {
	Mat4 view_proj;
	float camera_pos[4];
	float sun_dir[4];
	float sun_color[4];
	float ambient[4];
	int point_count;
	int spot_count;
	int pad[2];
	// ЛР4: матрицы "проекция * вид" источников света для теней и параметры теней
	Mat4 sun_shadow;
	Mat4 spot_shadow;
	float shadow_params[4]; // x - тень солнца, y - тень прожектора, z - номер прожектора, w - PCF
};

static_assert(sizeof(SceneData) == 288, "SceneData must match the uniform block in cone.vert");

struct PointLightData {
	float position[4];
	float color[4];
};

struct SpotLightData {
	float position[4];
	float direction[4];
	float color[4];
	float angles[4];
};

static_assert(sizeof(PointLightData) == 32, "PointLightData must match PointLight in cone.frag");
static_assert(sizeof(SpotLightData) == 64, "SpotLightData must match SpotLight in cone.frag");

struct ModelData {
	Mat4 model;
	Mat4 normal_matrix;
	float albedo[4];
	float specular[4];
};

static_assert(sizeof(ModelData) == 160, "ModelData must match the uniform block in cone.vert");

struct TexturePush {
	float time;
	float strength;
	float enabled;
	float padding;
};

struct UnlitPush {
	Mat4 mvp;
	float color[4];
};

static_assert(sizeof(UnlitPush) == 80, "UnlitPush must match the push constants in unlit.vert");

struct Object {
	float pos[3];
	float rot[3];
	float scale[3];
	float albedo[3];
	float specular[3];
	float shininess;
	bool vertex_colors;
	int texture_id;
	bool animated_texture;
	bool follow;
	float phase;
};

struct PointLight {
	float pos[3];
	float color[3];
	float intensity;
};

struct SpotLight {
	float pos[3];
	float dir[3];
	float color[3];
	float intensity;
	float inner;
	float outer;
};

constexpr int cone_segments = 48;
constexpr float cone_radius = 0.5f;
constexpr float cone_height = 1.0f;

constexpr int max_objects = 8;
constexpr int floor_model = max_objects;
constexpr int max_models = max_objects + 1;

constexpr int max_point_lights = 16;
constexpr int max_spot_lights = 16;

constexpr int texture_count = 3;
const char* texture_files[texture_count] = { "textures/checker.png", "textures/brick.png", "textures/stripes.png" };
const char* texture_names[texture_count] = { "Checker", "Brick", "Stripes" };
float warp_strength = 0.025f;

constexpr float marker_size = 0.15f;
constexpr float spot_cone_length = 2.5f;
constexpr int spot_ring_points = 16;
constexpr int spot_line_vertices = (spot_ring_points * 2 + 1) * 2;

const float palette[max_objects][3] = {
	{ 1.0f, 1.0f, 1.0f },
	{ 1.0f, 0.7f, 0.3f },
	{ 0.4f, 0.8f, 1.0f },
	{ 1.0f, 0.5f, 0.7f },
	{ 0.6f, 1.0f, 0.5f },
	{ 1.0f, 1.0f, 0.5f },
	{ 0.7f, 0.6f, 1.0f },
	{ 0.5f, 1.0f, 0.9f },
};

Object objects[max_objects];
int object_count = 2;
int selected = 0;

Object floor_obj;
bool show_floor = true;

bool perspective = true;
float fov = 60.0f;
float ortho_half_h = 2.5f;
float cam_pos[3] = { 0.0f, 1.5f, 6.5f };
float cam_yaw = 0.0f;
float cam_pitch = -10.0f;
float cam_speed = 4.0f;

float ambient_color[3] = { 0.30f, 0.32f, 0.40f };
float ambient_intensity = 0.35f;
bool sun_on = true;
float sun_dir[3] = { -0.4f, -1.0f, -0.3f };
float sun_color[3] = { 1.0f, 1.0f, 0.95f };
float sun_intensity = 0.4f;

// ЛР4: настройки теней (все меняются в окне ImGui в реальном времени)
bool sun_shadow_on = true;
bool spot_shadow_on = true;
int spot_shadow_index = 0;          // какой из прожекторов отбрасывает тень
bool shadow_pcf = true;             // сглаживание края тени (PCF 3x3 в шейдере)
float shadow_ortho_half = 6.0f;     // половина стороны квадрата, который покрывает ортографическая проекция солнца
float sun_distance = 20.0f;         // на каком расстоянии от центра сцены стоит "камера солнца"
float shadow_center[3] = { 0.0f, 0.0f, 0.0f }; // куда смотрит "камера солнца"
float depth_bias_constant = 1.25f;  // vkCmdSetDepthBias: constantFactor
float depth_bias_slope = 1.75f;     // vkCmdSetDepthBias: slopeFactor

PointLight point_lights[max_point_lights];
int point_count = 1;
int selected_point = 0;

SpotLight spot_lights[max_spot_lights];
int spot_count = 1;
int selected_spot = 0;

bool show_lights = true;

bool playing = true;
float speed = 1.0f;
float anim_time = 0.0f;
double last_time = 0.0;
float traj_radius = 1.5f;
float traj_height = 0.8f;
int freq_x = 3;
int freq_y = 2;
int freq_z = 1;
float spin = 90.0f;

struct Mesh {
	VkBuffer vertex_buffer;
	VmaAllocation vertex_alloc;
	VkBuffer index_buffer;
	VmaAllocation index_alloc;
	uint32_t index_count;
};

Mesh cone_mesh;
Mesh floor_mesh;
Mesh cube_mesh;

VkBuffer line_buffer;
VmaAllocation line_alloc;
uint32_t line_vertex_count;

VkDescriptorSetLayout scene_layout;
VkDescriptorSetLayout model_layout;
VkPipelineLayout pipeline_layout;
VkPipelineLayout unlit_layout;
VkPipeline pipeline;
VkPipeline unlit_pipeline;
VkPipeline line_pipeline;

VkDescriptorPool descriptor_pool;
VkDescriptorSet scene_set;
VkBuffer scene_buffer;
VmaAllocation scene_alloc;
VkBuffer point_buffer;
VmaAllocation point_alloc;
VkBuffer spot_buffer;
VmaAllocation spot_alloc;

VkDescriptorSet texture_sets[texture_count];
VkBuffer model_buffer = VK_NULL_HANDLE;
VmaAllocation model_alloc = nullptr;
VkDeviceSize model_stride = 0;

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};
Texture textures[texture_count];
VkSampler texture_sampler = VK_NULL_HANDLE;

// ЛР4: карта теней = изображение глубины, в которое мы рисуем сцену "глазами" источника света
constexpr VkFormat shadow_format = VK_FORMAT_D32_SFLOAT;
constexpr uint32_t sun_shadow_size = 4096;   // разрешение карты солнца: больше - чётче край тени
constexpr uint32_t spot_shadow_size = 2048;  // разрешение карты прожектора

struct ShadowMap {
	uint32_t size = 0;
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation alloc = nullptr;
	VkImageView view = VK_NULL_HANDLE;
	VkBuffer matrix_buffer = VK_NULL_HANDLE;     // uniform буфер с одной матрицей света
	VmaAllocation matrix_alloc = nullptr;
	VkDescriptorSet matrix_set = VK_NULL_HANDLE; // дескриптор этого буфера (set 0 теневого конвейера)
};
ShadowMap sun_shadow;
ShadowMap spot_shadow;
VkSampler shadow_sampler = VK_NULL_HANDLE;       // сэмплер со сравнением глубины (compareOp = LESS)
VkDescriptorSetLayout shadow_layout = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

VkCommandPool upload_pool = VK_NULL_HANDLE;

void normalize3(const float v[3], float out[3]) {
	const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);if (len < 0.0001f) {
		out[0] = 0.0f;
		out[1] = -1.0f;
		out[2] = 0.0f;
		return;
	}out[0] = v[0] / len;
	out[1] = v[1] / len;
	out[2] = v[2] / len;
}

void cross3(const float a[3], const float b[3], float out[3]) {
	out[0] = a[1] * b[2] - a[2] * b[1];
	out[1] = a[2] * b[0] - a[0] * b[2];
	out[2] = a[0] * b[1] - a[1] * b[0];
}

void initObject(int i) {
	Object& o = objects[i];for (int k = 0; k < 3; ++k) {
		o.pos[k] = 0.0f;
		o.rot[k] = 0.0f;
		o.scale[k] = 1.0f;
		o.albedo[k] = palette[i][k];
		o.specular[k] = 0.6f;
	}o.shininess = 48.0f;
	o.vertex_colors = false;
	o.texture_id = i % texture_count;
	o.animated_texture = (i == 0);if (i == 0) {
		for (int k = 0; k < 3; ++k) {
			o.scale[k] = 1.5f;
		}
		o.rot[0] = -20.0f;
		o.follow = false;
		o.phase = 0.0f;
	} else {
		for (int k = 0; k < 3; ++k) {
			o.scale[k] = 0.5f;
		}
		o.follow = true;
		o.phase = float(i) * 1.5f;
	}
}

void initFloor() {
	for (int k = 0; k < 3; ++k) {
		floor_obj.pos[k] = 0.0f;
		floor_obj.rot[k] = 0.0f;
		floor_obj.scale[k] = 1.0f;
		floor_obj.albedo[k] = 0.55f;
		floor_obj.specular[k] = 0.25f;
	}floor_obj.pos[1] = -1.0f;
	floor_obj.scale[0] = 30.0f;
	floor_obj.scale[2] = 30.0f;
	floor_obj.albedo[2] = 0.62f;
	floor_obj.shininess = 24.0f;
	floor_obj.vertex_colors = false;
	floor_obj.texture_id = 1;
	floor_obj.animated_texture = false;
	floor_obj.follow = false;
	floor_obj.phase = 0.0f;
}

void initPointLight(int i) {
	PointLight& p = point_lights[i];const float a = 0.8f + 2.1f * float(i);
	p.pos[0] = 2.5f * std::cos(a);
	p.pos[1] = 0.8f;
	p.pos[2] = 2.5f * std::sin(a);for (int k = 0; k < 3; ++k) {
		p.color[k] = palette[(i + 1) % max_objects][k];
	}p.intensity = 4.0f;
}

void initSpotLight(int i) {
	SpotLight& s = spot_lights[i];const float side = (i % 2 == 0) ? -1.0f : 1.0f;
	s.pos[0] = side * 1.5f;
	s.pos[1] = 3.0f;
	s.pos[2] = 1.0f - 1.5f * float(i / 2);const float to_center[3] = { -s.pos[0], -s.pos[1], -s.pos[2] };
	normalize3(to_center, s.dir);for (int k = 0; k < 3; ++k) {
		s.color[k] = palette[(i * 3) % max_objects][k];
	}s.intensity = 10.0f;
	s.inner = 15.0f;
	s.outer = 28.0f;
}

void makeMatrices(const Object& o, Mat4& model, Mat4& normal_matrix) {
	float x = o.pos[0];
	float y = o.pos[1];
	float z = o.pos[2];
	float rx = o.rot[0];
	float ry = o.rot[1];
	float rz = o.rot[2];if (o.follow) {
		const float t = anim_time + o.phase;
		x += traj_radius * std::sin(float(freq_x) * t);
		y += traj_height * std::sin(float(freq_y) * t);
		z += traj_radius * std::cos(float(freq_z) * t);
		ry += spin * t;
		rx += spin * 0.5f * t;
	}const Mat4 move = mat_translate(x, y, z);
	const Mat4 rot = mat_mul(mat_rotate_z(to_rad(rz)),
	                         mat_mul(mat_rotate_y(to_rad(ry)), mat_rotate_x(to_rad(rx))));
	const Mat4 size = mat_scale(o.scale[0], o.scale[1], o.scale[2]);model = mat_mul(move, mat_mul(rot, size));
	normal_matrix = mat_mul(rot, mat_scale(1.0f / o.scale[0], 1.0f / o.scale[1], 1.0f / o.scale[2]));
}

Mat4 makeView() {
	const Mat4 move = mat_translate(-cam_pos[0], -cam_pos[1], -cam_pos[2]);
	const Mat4 turn = mat_mul(mat_rotate_x(to_rad(-cam_pitch)), mat_rotate_y(to_rad(-cam_yaw)));
	return mat_mul(turn, move);
}

void moveCamera(float dt) {
	ImGuiIO& io = ImGui::GetIO();if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
		cam_yaw -= io.MouseDelta.x * 0.2f;
		cam_pitch -= io.MouseDelta.y * 0.2f;	if (cam_pitch > 89.0f) {
			cam_pitch = 89.0f;
		}
		if (cam_pitch < -89.0f) {
			cam_pitch = -89.0f;
		}
		if (cam_yaw > 180.0f) {
			cam_yaw -= 360.0f;
		}
		if (cam_yaw < -180.0f) {
			cam_yaw += 360.0f;
		}
	}if (io.WantCaptureKeyboard) {
		return;
	}const float yaw = to_rad(cam_yaw);
	const float pitch = to_rad(cam_pitch);const float fx = -std::sin(yaw) * std::cos(pitch);
	const float fy = std::sin(pitch);
	const float fz = -std::cos(yaw) * std::cos(pitch);
	const float rx = std::cos(yaw);
	const float rz = -std::sin(yaw);const float step = cam_speed * dt;if (ImGui::IsKeyDown(ImGuiKey_W)) {
		cam_pos[0] += fx * step;
		cam_pos[1] += fy * step;
		cam_pos[2] += fz * step;
	}
	if (ImGui::IsKeyDown(ImGuiKey_S)) {
		cam_pos[0] -= fx * step;
		cam_pos[1] -= fy * step;
		cam_pos[2] -= fz * step;
	}
	if (ImGui::IsKeyDown(ImGuiKey_D)) {
		cam_pos[0] += rx * step;
		cam_pos[2] += rz * step;
	}
	if (ImGui::IsKeyDown(ImGuiKey_A)) {
		cam_pos[0] -= rx * step;
		cam_pos[2] -= rz * step;
	}
	if (ImGui::IsKeyDown(ImGuiKey_E)) {
		cam_pos[1] += step;
	}
	if (ImGui::IsKeyDown(ImGuiKey_Q)) {
		cam_pos[1] -= step;
	}
}

// ЛР4: матрица света для солнца = ортографическая проекция * LookAt.
// "Камера солнца" стоит позади центра сцены против направления света и смотрит на центр.
Mat4 makeSunMatrix() {
	float dir[3];
	normalize3(sun_dir, dir);
	const float eye[3] = {
		shadow_center[0] - dir[0] * sun_distance,
		shadow_center[1] - dir[1] * sun_distance,
		shadow_center[2] - dir[2] * sun_distance,
	};
	// если солнце светит строго вертикально, "вверх" по оси Y выбирать нельзя - получим вырожденную матрицу
	float up[3] = { 0.0f, 1.0f, 0.0f };
	if (std::fabs(dir[1]) > 0.99f) {
		up[1] = 0.0f;
		up[2] = 1.0f;
	}
	const Mat4 view = mat_look_at(eye, shadow_center, up);
	// объём проекции: квадрат со стороной 2*shadow_ortho_half в плоскости, перпендикулярной лучам,
	// по глубине от 0.1 до 2*sun_distance (должно хватать, чтобы охватить все объекты)
	const Mat4 proj = mat_ortho(shadow_ortho_half, 1.0f, 0.1f, sun_distance * 2.0f);
	return mat_mul(proj, view);
}

// ЛР4: матрица света для прожектора = перспективная проекция * LookAt.
// Угол обзора - полный внешний угол конуса (с небольшим запасом).
Mat4 makeSpotMatrix(const SpotLight& s) {
	float dir[3];
	normalize3(s.dir, dir);
	const float center[3] = { s.pos[0] + dir[0], s.pos[1] + dir[1], s.pos[2] + dir[2] };
	float up[3] = { 0.0f, 1.0f, 0.0f };
	if (std::fabs(dir[1]) > 0.99f) {
		up[1] = 0.0f;
		up[2] = 1.0f;
	}
	const Mat4 view = mat_look_at(s.pos, center, up);
	float fov_deg = 2.0f * s.outer + 4.0f;
	if (fov_deg > 170.0f) {
		fov_deg = 170.0f;
	}
	const Mat4 proj = mat_perspective(to_rad(fov_deg), 1.0f, 0.1f, 50.0f);
	return mat_mul(proj, view);
}

void vertexColor(const float pos[3], float color[3]) {
	color[0] = pos[0] / (2.0f * cone_radius) + 0.5f;
	color[1] = pos[1] / cone_height + 0.5f;
	color[2] = pos[2] / (2.0f * cone_radius) + 0.5f;
}

void addVertex(std::vector<Vertex>& vertices, float x, float y, float z,
               float nx, float ny, float nz) {
	Vertex v = {};
	v.pos[0] = x;
	v.pos[1] = y;
	v.pos[2] = z;
	v.normal[0] = nx;
	v.normal[1] = ny;
	v.normal[2] = nz;
	vertexColor(v.pos, v.color);
	vertices.push_back(v);
}

void addPlainVertex(std::vector<Vertex>& vertices, float x, float y, float z,
                    float nx, float ny, float nz) {
	Vertex v = {};
	v.pos[0] = x;
	v.pos[1] = y;
	v.pos[2] = z;
	v.normal[0] = nx;
	v.normal[1] = ny;
	v.normal[2] = nz;
	v.color[0] = 1.0f;
	v.color[1] = 1.0f;
	v.color[2] = 1.0f;
	vertices.push_back(v);
}

// Конус: отдельные вершины на шве U=0/1, иначе текстура растягивается через шов.
void buildCone(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
    const float half_h = cone_height * 0.5f;
    const float slant = std::sqrt(cone_height * cone_height + cone_radius * cone_radius);
    const float n_side = cone_height / slant;
    const float n_up = cone_radius / slant;

    auto addUV = [&](float x,float y,float z,float nx,float ny,float nz,float u,float v) {
        addVertex(vertices,x,y,z,nx,ny,nz);
        Vertex& vertex = vertices.back();
        vertex.uv[0]=u; vertex.uv[1]=v;
        indices.push_back(uint16_t(vertices.size()-1));
    };
    for (int i=0; i<cone_segments; ++i) {
        const float a0 = 2.0f*pi*float(i)/float(cone_segments);
        const float a1 = 2.0f*pi*float(i+1)/float(cone_segments);
        const float am = (a0+a1)*0.5f;
        const float u0 = float(i)/float(cone_segments);
        const float u1 = float(i+1)/float(cone_segments);
        const float x0=cone_radius*std::cos(a0), z0=cone_radius*std::sin(a0);
        const float x1=cone_radius*std::cos(a1), z1=cone_radius*std::sin(a1);
        // Бок: острие -> следующая точка -> текущая точка
        addUV(0,half_h,0,n_side*std::cos(am),n_up,n_side*std::sin(am),(u0+u1)*0.5f,0);
        addUV(x1,-half_h,z1,n_side*std::cos(a1),n_up,n_side*std::sin(a1),u1,1);
        addUV(x0,-half_h,z0,n_side*std::cos(a0),n_up,n_side*std::sin(a0),u0,1);
        // Дно: отдельная плоская UV-развёртка
        addUV(0,-half_h,0,0,-1,0,0.5f,0.5f);
        addUV(x0,-half_h,z0,0,-1,0,0.5f+0.5f*std::cos(a0),0.5f+0.5f*std::sin(a0));
        addUV(x1,-half_h,z1,0,-1,0,0.5f+0.5f*std::cos(a1),0.5f+0.5f*std::sin(a1));
    }
}

void buildFloor(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
    addPlainVertex(vertices, -0.5f,0.0f,-0.5f,0.0f,1.0f,0.0f);
    addPlainVertex(vertices, -0.5f,0.0f, 0.5f,0.0f,1.0f,0.0f);
    addPlainVertex(vertices,  0.5f,0.0f, 0.5f,0.0f,1.0f,0.0f);
    addPlainVertex(vertices,  0.5f,0.0f,-0.5f,0.0f,1.0f,0.0f);
    const float uv[4][2] = {{0,0},{0,1},{1,1},{1,0}};
    for (int i=0; i<4; ++i) {
        vertices[i].uv[0]=uv[i][0]; vertices[i].uv[1]=uv[i][1];
    }
    const uint16_t list[] = {0,1,2,0,2,3};
    indices.insert(indices.end(),std::begin(list),std::end(list));
}

void buildCube(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	for (int i = 0; i < 8; ++i) {
		const float x = (i & 1) ? 0.5f : -0.5f;
		const float y = (i & 2) ? 0.5f : -0.5f;
		const float z = (i & 4) ? 0.5f : -0.5f;
		addPlainVertex(vertices, x, y, z, 0.0f, 0.0f, 0.0f);
	}const uint16_t list[] = {
		0, 2, 3, 0, 3, 1,
		4, 5, 7, 4, 7, 6,
		0, 4, 6, 0, 6, 2,
		1, 3, 7, 1, 7, 5,
		0, 1, 5, 0, 5, 4,
		2, 6, 7, 2, 7, 3,
	};
	for (uint16_t index : list) {
		indices.push_back(index);
	}
}

void addLine(std::vector<Vertex>& vertices, const float a[3], const float b[3]) {
	Vertex v = {};for (int k = 0; k < 3; ++k) {
		v.pos[k] = a[k];
	}
	vertices.push_back(v);for (int k = 0; k < 3; ++k) {
		v.pos[k] = b[k];
	}
	vertices.push_back(v);
}

void addSpotCone(std::vector<Vertex>& vertices, const SpotLight& s) {
	float dir[3];
	normalize3(s.dir, dir);float ref[3] = { 0.0f, 1.0f, 0.0f };
	if (std::fabs(dir[1]) > 0.99f) {
		ref[0] = 1.0f;
		ref[1] = 0.0f;
	}float right[3];
	cross3(dir, ref, right);
	normalize3(right, right);float up[3];
	cross3(right, dir, up);const float radius = spot_cone_length * std::tan(to_rad(s.outer));float center[3];
	for (int k = 0; k < 3; ++k) {
		center[k] = s.pos[k] + dir[k] * spot_cone_length;
	}float ring[spot_ring_points][3];
	for (int i = 0; i < spot_ring_points; ++i) {
		const float a = 2.0f * pi * float(i) / float(spot_ring_points);
		for (int k = 0; k < 3; ++k) {
			ring[i][k] = center[k] + radius * (right[k] * std::cos(a) + up[k] * std::sin(a));
		}
	}addLine(vertices, s.pos, center);for (int i = 0; i < spot_ring_points; ++i) {
		addLine(vertices, s.pos, ring[i]);
		addLine(vertices, ring[i], ring[(i + 1) % spot_ring_points]);
	}
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& alloc) {
	auto& context = graphics::internal::context;const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};const VmaAllocationCreateInfo alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};return vmaCreateBuffer(context.allocator, &buffer_info, &alloc_info,
	                       &buffer, &alloc, nullptr) == VK_SUCCESS;
}

// Одноразовая команда для переноса из RAM в VRAM (не для каждого кадра).
bool uploadBuffer(VkBuffer dst, const void* bytes, VkDeviceSize size) {
    auto& ctx = graphics::internal::context;
    VkBuffer staging=VK_NULL_HANDLE;
    VmaAllocation stagingAlloc=nullptr;
    if (!createBuffer(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,staging,stagingAlloc)) return false;
    if (vmaCopyMemoryToAllocation(ctx.allocator, bytes, stagingAlloc, 0, size) != VK_SUCCESS) {
        vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc); return false;
    }
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool=upload_pool; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount=1;
    VkCommandBuffer cmd=VK_NULL_HANDLE;
    if(vkAllocateCommandBuffers(ctx.device,&ai,&cmd)!=VK_SUCCESS) {
        vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc); return false;
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd,&bi);
    VkBufferCopy region{}; region.size=size;
    vkCmdCopyBuffer(cmd,staging,dst,1,&region);
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
    barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer=dst; barrier.offset=0; barrier.size=size;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         0,0,nullptr,1,&barrier,0,nullptr);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
    const bool ok=vkQueueSubmit(ctx.graphics_queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS &&
                  vkQueueWaitIdle(ctx.graphics_queue)==VK_SUCCESS;
    vkFreeCommandBuffers(ctx.device,upload_pool,1,&cmd);
    vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);
    return ok;
}

bool createGpuBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& b, VmaAllocation& a) {
    auto& ctx=graphics::internal::context;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size=size;bi.usage=usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo alloc{};
    alloc.usage=VMA_MEMORY_USAGE_AUTO;
    alloc.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    return vmaCreateBuffer(ctx.allocator,&bi,&alloc,&b,&a,nullptr)==VK_SUCCESS;
}

bool createUploadPool() {
    auto& ctx=graphics::internal::context;
    VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    info.queueFamilyIndex=ctx.graphics_queue_index;
    info.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    return vkCreateCommandPool(ctx.device,&info,nullptr,&upload_pool)==VK_SUCCESS;
}

bool createMesh(Mesh& mesh, const std::vector<Vertex>& vertices,
                const std::vector<uint16_t>& indices) {
    mesh.index_count = uint32_t(indices.size());
    const VkDeviceSize vsize=vertices.size()*sizeof(Vertex);
    const VkDeviceSize isize=indices.size()*sizeof(uint16_t);
    if(!createGpuBuffer(vsize,VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,mesh.vertex_buffer,mesh.vertex_alloc) ||
       !createGpuBuffer(isize,VK_BUFFER_USAGE_INDEX_BUFFER_BIT,mesh.index_buffer,mesh.index_alloc))
        return false;
    return uploadBuffer(mesh.vertex_buffer,vertices.data(),vsize) &&
           uploadBuffer(mesh.index_buffer,indices.data(),isize);
}

void destroyMesh(Mesh& mesh) {
	auto& context = graphics::internal::context;vmaDestroyBuffer(context.allocator, mesh.index_buffer, mesh.index_alloc);
	vmaDestroyBuffer(context.allocator, mesh.vertex_buffer, mesh.vertex_alloc);
	mesh = {};
}

bool createMeshes() {
	std::vector<Vertex> vertices;
	std::vector<uint16_t> indices;buildCone(vertices, indices);
	if (!createMesh(cone_mesh, vertices, indices)) {
		return false;
	}vertices.clear();
	indices.clear();
	buildFloor(vertices, indices);
	if (!createMesh(floor_mesh, vertices, indices)) {
		return false;
	}vertices.clear();
	indices.clear();
	buildCube(vertices, indices);
	return createMesh(cube_mesh, vertices, indices);
}

bool createLineBuffer() {
	const VkDeviceSize size = VkDeviceSize(max_spot_lights) * spot_line_vertices * sizeof(Vertex);if (!createBuffer(size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, line_buffer, line_alloc)) {
		std::cerr << "Failed to create line buffer\n";
		return false;
	}return true;
}

// stb_image читает реальные PNG-файлы, staging переносит пиксели в VkImage.
bool createTextures() {
    auto& ctx=graphics::internal::context;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter=VK_FILTER_LINEAR;sci.minFilter=VK_FILTER_LINEAR;
    sci.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxLod=0.0f;
    if(vkCreateSampler(ctx.device,&sci,nullptr,&texture_sampler)!=VK_SUCCESS) return false;

    for(int i=0;i<texture_count;++i) {
        int width=0,height=0,channels=0;
        stbi_uc* pixels=stbi_load(texture_files[i],&width,&height,&channels,STBI_rgb_alpha);
        if(!pixels || width<=0 || height<=0) {
            std::cerr << "Texture load failed: " << texture_files[i] << "\n";
            if(pixels) stbi_image_free(pixels);
            return false;
        }
        const VkDeviceSize bytes=VkDeviceSize(width)*VkDeviceSize(height)*4;
        VkBuffer staging=VK_NULL_HANDLE; VmaAllocation stagingAlloc=nullptr;
        bool stageOk=createBuffer(bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,staging,stagingAlloc);
        if(stageOk) stageOk=vmaCopyMemoryToAllocation(ctx.allocator,pixels,stagingAlloc,0,bytes)==VK_SUCCESS;
        stbi_image_free(pixels);
        if(!stageOk) return false;
        Texture& t=textures[i];
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType=VK_IMAGE_TYPE_2D;ii.extent={uint32_t(width),uint32_t(height),1};
        ii.mipLevels=1;ii.arrayLayers=1;ii.format=VK_FORMAT_R8G8B8A8_SRGB;
        ii.tiling=VK_IMAGE_TILING_OPTIMAL;ii.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
        ii.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.samples=VK_SAMPLE_COUNT_1_BIT;ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo va{};va.usage=VMA_MEMORY_USAGE_AUTO;
        va.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if(vmaCreateImage(ctx.allocator,&ii,&va,&t.image,&t.allocation,nullptr)!=VK_SUCCESS) {
            vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;
        }
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image=t.image;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=ii.format;
        vi.subresourceRange.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange.levelCount=1;vi.subresourceRange.layerCount=1;
        if(vkCreateImageView(ctx.device,&vi,nullptr,&t.view)!=VK_SUCCESS) {
            vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;
        }
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool=upload_pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
        VkCommandBuffer cmd=VK_NULL_HANDLE;
        if(vkAllocateCommandBuffers(ctx.device,&ai,&cmd)!=VK_SUCCESS) {
            vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd,&bi);
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        barrier.image=t.image;barrier.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.subresourceRange.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.levelCount=1;barrier.subresourceRange.layerCount=1;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,0,nullptr,0,nullptr,1,&barrier);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount=1;
        region.imageExtent={uint32_t(width),uint32_t(height),1};
        vkCmdCopyBufferToImage(cmd,staging,t.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&region);
        barrier.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0,0,nullptr,0,nullptr,1,&barrier);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
        const bool ok=vkQueueSubmit(ctx.graphics_queue,1,&submit,VK_NULL_HANDLE)==VK_SUCCESS &&
                      vkQueueWaitIdle(ctx.graphics_queue)==VK_SUCCESS;
        vkFreeCommandBuffers(ctx.device,upload_pool,1,&cmd);
        vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);
        if(!ok) return false;
    }
    return true;
}

// ЛР4: создаёт одну карту теней: изображение глубины (в него рисуем и из него читаем в шейдере),
// его view и маленький uniform буфер под матрицу света.
bool createShadowMap(ShadowMap& map, uint32_t size) {
	auto& ctx = graphics::internal::context;
	map.size = size;

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = { size, size, 1 },          // карта теней квадратная
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		// DEPTH_STENCIL_ATTACHMENT - рисуем глубину, SAMPLED - потом читаем её из фрагментного шейдера
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo alloc_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	if (vmaCreateImage(ctx.allocator, &image_info, &alloc_info, &map.image, &map.alloc, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = map.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.levelCount = 1,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(ctx.device, &view_info, nullptr, &map.view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image view\n";
		return false;
	}

	return createBuffer(sizeof(Mat4), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                    map.matrix_buffer, map.matrix_alloc);
}

void destroyShadowMap(ShadowMap& map) {
	auto& ctx = graphics::internal::context;
	if (map.matrix_buffer) vmaDestroyBuffer(ctx.allocator, map.matrix_buffer, map.matrix_alloc);
	if (map.view) vkDestroyImageView(ctx.device, map.view, nullptr);
	if (map.image) vmaDestroyImage(ctx.allocator, map.image, map.alloc);
	map = {};
}

// ЛР4: карты теней + специальный сэмплер со сравнением глубины.
bool createShadowResources() {
	auto& ctx = graphics::internal::context;

	if (!createShadowMap(sun_shadow, sun_shadow_size) || !createShadowMap(spot_shadow, spot_shadow_size)) {
		return false;
	}

	// Умеет ли формат глубины линейную фильтрацию? Если да - получим аппаратное сглаживание 2x2 (билинейное PCF).
	VkFormatProperties props = {};
	vkGetPhysicalDeviceFormatProperties(ctx.physical_device, shadow_format, &props);
	const bool can_filter = (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
	const VkFilter filter = can_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = filter,
		.minFilter = filter,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		// За пределами карты теней возвращаем цвет границы. Белый = глубина 1.0 = "света нет препятствий" = нет тени.
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		// Главное отличие от обычного сэмплера: аппаратное сравнение глубины.
		// Сэмплер сравнивает переданную глубину точки (ref) со значением в карте: результат = ref < texel ? 1 : 0.
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return vkCreateSampler(ctx.device, &sampler_info, nullptr, &shadow_sampler) == VK_SUCCESS;
}

bool createDescriptors() {
    auto& ctx=graphics::internal::context;
    const VkDescriptorSetLayoutBinding sceneBindings[] = {
        {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        // ЛР4: карты теней (текстура глубины + сэмплер со сравнением), читаются во фрагментном шейдере
        {3,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {4,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
    };
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount=5;li.pBindings=sceneBindings;
    if(vkCreateDescriptorSetLayout(ctx.device,&li,nullptr,&scene_layout)!=VK_SUCCESS) return false;

    // ЛР4: layout для теневого конвейера: set 0 - один uniform буфер с матрицей света (вместо буфера сцены)
    const VkDescriptorSetLayoutBinding shadowBinding = {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT,nullptr};
    li.bindingCount=1;li.pBindings=&shadowBinding;
    if(vkCreateDescriptorSetLayout(ctx.device,&li,nullptr,&shadow_layout)!=VK_SUCCESS) return false;
    // (model_layout ниже создаётся тем же li, поэтому bindingCount/pBindings там выставляются заново)
    const VkDescriptorSetLayoutBinding modelBindings[] = {
        {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
    };
    li.bindingCount=2;li.pBindings=modelBindings;
    if(vkCreateDescriptorSetLayout(ctx.device,&li,nullptr,&model_layout)!=VK_SUCCESS) return false;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(ctx.physical_device,&properties);
    VkDeviceSize alignment=properties.limits.minUniformBufferOffsetAlignment;
    if(alignment==0) alignment=1;
    model_stride=((sizeof(ModelData)+alignment-1)/alignment)*alignment;
    if(model_stride*max_models > std::numeric_limits<uint32_t>::max()) return false;

    if(!createBuffer(sizeof(SceneData),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,scene_buffer,scene_alloc) ||
       !createBuffer(sizeof(PointLightData)*max_point_lights,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,point_buffer,point_alloc) ||
       !createBuffer(sizeof(SpotLightData)*max_spot_lights,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,spot_buffer,spot_alloc) ||
       !createBuffer(model_stride*max_models,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,model_buffer,model_alloc)) return false;

    // ЛР4: добавились 2 uniform буфера с матрицами света, 2 сэмплера карт теней в наборе сцены и 2 набора для теневых проходов
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1+2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,texture_count},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,texture_count+2}
    };
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets=1+texture_count+2;pi.poolSizeCount=4;pi.pPoolSizes=sizes;
    if(vkCreateDescriptorPool(ctx.device,&pi,nullptr,&descriptor_pool)!=VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool=descriptor_pool;ai.descriptorSetCount=1;ai.pSetLayouts=&scene_layout;
    if(vkAllocateDescriptorSets(ctx.device,&ai,&scene_set)!=VK_SUCCESS) return false;
    const VkDescriptorBufferInfo sceneInfos[] = {
        {scene_buffer,0,sizeof(SceneData)},
        {point_buffer,0,sizeof(PointLightData)*max_point_lights},
        {spot_buffer,0,sizeof(SpotLightData)*max_spot_lights}
    };
    VkWriteDescriptorSet writes[3]{};
    for(uint32_t i=0;i<3;++i) {
        writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet=scene_set;writes[i].dstBinding=i;
        writes[i].descriptorCount=1;
        writes[i].descriptorType=i==0?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo=&sceneInfos[i];
    }
    vkUpdateDescriptorSets(ctx.device,3,writes,0,nullptr);

    // ЛР4: связываем карты теней (view глубины + сэмплер со сравнением) с bindings 3 и 4 набора сцены.
    // Layout SHADER_READ_ONLY_OPTIMAL - в него изображение переводится барьером после рисования карты.
    const VkDescriptorImageInfo shadowInfos[] = {
        {shadow_sampler,sun_shadow.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {shadow_sampler,spot_shadow.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkWriteDescriptorSet shadowWrites[2]{};
    for(uint32_t i=0;i<2;++i) {
        shadowWrites[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        shadowWrites[i].dstSet=scene_set;shadowWrites[i].dstBinding=3+i;
        shadowWrites[i].descriptorCount=1;
        shadowWrites[i].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        shadowWrites[i].pImageInfo=&shadowInfos[i];
    }
    vkUpdateDescriptorSets(ctx.device,2,shadowWrites,0,nullptr);

    // ЛР4: наборы дескрипторов теневых проходов: каждый указывает на свой буфер с матрицей света
    ShadowMap* shadowMaps[] = {&sun_shadow,&spot_shadow};
    for(ShadowMap* map:shadowMaps) {
        VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sai.descriptorPool=descriptor_pool;sai.descriptorSetCount=1;sai.pSetLayouts=&shadow_layout;
        if(vkAllocateDescriptorSets(ctx.device,&sai,&map->matrix_set)!=VK_SUCCESS) return false;
        const VkDescriptorBufferInfo matrixInfo{map->matrix_buffer,0,sizeof(Mat4)};
        VkWriteDescriptorSet w{};
        w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet=map->matrix_set;w.dstBinding=0;w.descriptorCount=1;
        w.descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;w.pBufferInfo=&matrixInfo;
        vkUpdateDescriptorSets(ctx.device,1,&w,0,nullptr);
    }

    std::vector<VkDescriptorSetLayout> layouts(texture_count,model_layout);
    ai.descriptorSetCount=texture_count;ai.pSetLayouts=layouts.data();
    if(vkAllocateDescriptorSets(ctx.device,&ai,texture_sets)!=VK_SUCCESS) return false;
    for(int i=0;i<texture_count;++i) {
        VkDescriptorBufferInfo modelInfo{model_buffer,0,sizeof(ModelData)};
        VkDescriptorImageInfo texInfo{texture_sampler,textures[i].view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet mat[2]{};
        mat[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        mat[0].dstSet=texture_sets[i];mat[0].dstBinding=0;
        mat[0].descriptorCount=1;mat[0].descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        mat[0].pBufferInfo=&modelInfo;
        mat[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        mat[1].dstSet=texture_sets[i];mat[1].dstBinding=1;
        mat[1].descriptorCount=1;mat[1].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        mat[1].pImageInfo=&texInfo;
        vkUpdateDescriptorSets(ctx.device,2,mat,0,nullptr);
    }
    return true;
}

bool loadShader(const char* path, VkShaderModule& module) {
	auto& context = graphics::internal::context;std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader " << path
		          << " (run the app from the project root directory)\n";
		return false;
	}const size_t size = size_t(file.tellg());
	if (size == 0 || size % 4 != 0) {
		std::cerr << "Shader " << path << " is not a valid SPIR-V file\n";
		return false;
	}std::vector<uint32_t> code(size / 4);
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module for " << path << '\n';
		return false;
	}return true;
}

bool makePipeline(VkPipelineLayout layout, const char* vert_path, const char* frag_path,
                  VkPrimitiveTopology topology, uint32_t attribute_count,
                  VkPipeline& result_pipeline) {
	auto& context = graphics::internal::context;VkShaderModule vert = VK_NULL_HANDLE;
	VkShaderModule frag = VK_NULL_HANDLE;if (!loadShader(vert_path, vert) || !loadShader(frag_path, frag)) {
		vkDestroyShaderModule(context.device, vert, nullptr);
		vkDestroyShaderModule(context.device, frag, nullptr);
		return false;
	}const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, pos),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
		{
			.location = 3,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = attribute_count,
		.pVertexAttributeDescriptions = vertex_attributes,
	};const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = topology,
	};const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};const VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = sizeof(stages) / sizeof(stages[0]),
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic,
		.layout = layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &result_pipeline);vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);if (result != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}return true;
}

// ЛР4: конвейер, который рисует глубину сцены в карту теней.
// - единственная шейдерная стадия: вершинный шейдер shadow.vert;
// - нет ни VkRenderPass, ни VkFramebuffer: формат карты глубины описан в VkPipelineRenderingCreateInfo (dynamic rendering);
// - цветных вложений нет, поэтому нет и цветового blend;
// - смещение глубины (depth bias) включено и задаётся динамически, чтобы менять его слайдерами.
bool makeShadowPipeline() {
	auto& context = graphics::internal::context;

	const VkDescriptorSetLayout set_layouts[] = { shadow_layout, model_layout };
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = sizeof(set_layouts) / sizeof(set_layouts[0]),
		.pSetLayouts = set_layouts,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &shadow_pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline layout\n";
		return false;
	}

	VkShaderModule vert = VK_NULL_HANDLE;
	if (!loadShader("shaders/shadow.vert.spv", vert)) {
		return false;
	}
	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vert,
		.pName = "main",
	};

	// Тот же вершинный буфер, что и у основного конвейера, но читаем только позицию
	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription vertex_attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, pos),
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &vertex_attribute,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		// Отсечение не включаем: наш конус и плоскость пересекаются с лучами света с обеих сторон,
		// а порядок обхода вершин мог перевернуться из-за отражения оси Y в матрицах проекции.
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_TRUE, // смещение глубины при записи в карту (борьба с "shadow acne")
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	// Цветных вложений нет, поэтому attachmentCount = 0
	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	// Dynamic rendering: вместо render pass конвейеру говорим только формат вложений.
	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.colorAttachmentCount = 0,
		.depthAttachmentFormat = shadow_format,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering_info,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic,
		.layout = shadow_pipeline_layout,
		.renderPass = VK_NULL_HANDLE, // render pass не используется
	};
	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &shadow_pipeline);
	vkDestroyShaderModule(context.device, vert, nullptr);
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create shadow graphics pipeline\n";
		return false;
	}
	return true;
}

bool createPipelines() {
	auto& context = graphics::internal::context;const VkDescriptorSetLayout set_layouts[] = { scene_layout, model_layout };const VkPushConstantRange texture_push_range = {
		.stageFlags=VK_SHADER_STAGE_FRAGMENT_BIT, .offset=0, .size=sizeof(TexturePush)
	};
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = sizeof(set_layouts) / sizeof(set_layouts[0]),
		.pSetLayouts = set_layouts,
		.pushConstantRangeCount=1,
		.pPushConstantRanges=&texture_push_range,
	};if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}const VkPushConstantRange push_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(UnlitPush),
	};const VkPipelineLayoutCreateInfo unlit_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_range,
	};if (vkCreatePipelineLayout(context.device, &unlit_info, nullptr,
	                           &unlit_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout for unlit shapes\n";
		return false;
	}return makePipeline(pipeline_layout, "shaders/cone.vert.spv", "shaders/cone.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 4, pipeline) &&
	       makePipeline(unlit_layout, "shaders/unlit.vert.spv", "shaders/unlit.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 1, unlit_pipeline) &&
	       makePipeline(unlit_layout, "shaders/unlit.vert.spv", "shaders/unlit.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST, 1, line_pipeline) &&
	       makeShadowPipeline(); // ЛР4
}

void drawMaterial(Object& o) {
	ImGui::ColorEdit3("Albedo", o.albedo);
	ImGui::ColorEdit3("Specular color", o.specular);
	ImGui::SliderFloat("Shininess", &o.shininess, 1.0f, 256.0f, "%.0f",
	                   ImGuiSliderFlags_Logarithmic);
	ImGui::Checkbox("Multiply by vertex colors", &o.vertex_colors);
	ImGui::Combo("Texture", &o.texture_id, texture_names, texture_count);
	ImGui::Checkbox("Animated texture effect", &o.animated_texture);
	if(o.animated_texture) ImGui::SliderFloat("Wave strength", &warp_strength, 0.0f, 0.12f);
}

void drawInterface() {
	ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(380.0f, 720.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 4 - Shadow mapping");ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("camera");	if (ImGui::RadioButton("Perspective", perspective)) {
			perspective = true;
		}
		ImGui::SameLine();
		if (ImGui::RadioButton("Orthographic", !perspective)) {
			perspective = false;
		}	ImGui::SliderFloat3("Position", cam_pos, -15.0f, 15.0f);
		ImGui::SliderFloat("Yaw (deg)", &cam_yaw, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch (deg)", &cam_pitch, -89.0f, 89.0f);	if (perspective) {
			ImGui::SliderFloat("FOV (deg)", &fov, 20.0f, 120.0f);
		} else {
			ImGui::SliderFloat("Ortho half-height", &ortho_half_h, 0.5f, 10.0f);
		}	ImGui::SliderFloat("Move speed", &cam_speed, 0.5f, 15.0f);
		ImGui::TextWrapped("W/S/A/D - move, E/Q - up/down, "
		                   "hold right mouse button over the scene - look around");	if (ImGui::Button("Reset camera")) {
			cam_pos[0] = 0.0f;
			cam_pos[1] = 1.5f;
			cam_pos[2] = 6.5f;
			cam_yaw = 0.0f;
			cam_pitch = -10.0f;
			fov = 60.0f;
		}	ImGui::PopID();
	}if (ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("lighting");	ImGui::SeparatorText("Ambient light");
		ImGui::ColorEdit3("Ambient color", ambient_color);
		ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 1.0f);	ImGui::SeparatorText("Directional light");
		ImGui::Checkbox("Enabled", &sun_on);
		ImGui::SliderFloat3("Direction", sun_dir, -1.0f, 1.0f);
		ImGui::ColorEdit3("Color", sun_color);
		ImGui::SliderFloat("Intensity", &sun_intensity, 0.0f, 5.0f);	ImGui::SeparatorText("Visualization");
		ImGui::Checkbox("Show light markers", &show_lights);	ImGui::PopID();
	}if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
		// ЛР4: управление картами теней
		ImGui::PushID("shadows");
		ImGui::SeparatorText("Sun shadow (orthographic)");
		ImGui::Checkbox("Sun casts shadow", &sun_shadow_on);
		ImGui::SliderFloat("Ortho area (half-size)", &shadow_ortho_half, 1.0f, 20.0f);
		ImGui::Text("Covered area: %.1f x %.1f units", 2.0f * shadow_ortho_half, 2.0f * shadow_ortho_half);
		ImGui::SliderFloat("Sun distance", &sun_distance, 5.0f, 60.0f);
		ImGui::SliderFloat3("Look-at target", shadow_center, -10.0f, 10.0f);
		ImGui::SeparatorText("Spot light shadow (perspective)");
		ImGui::Checkbox("Spot light casts shadow", &spot_shadow_on);
		if (spot_count > 1) {
			ImGui::SliderInt("Shadow spot light", &spot_shadow_index, 0, spot_count - 1);
		}
		ImGui::SeparatorText("Quality");
		ImGui::SliderFloat("Depth bias (constant)", &depth_bias_constant, 0.0f, 50.0f);
		ImGui::SliderFloat("Depth bias (slope)", &depth_bias_slope, 0.0f, 8.0f);
		ImGui::Checkbox("PCF 3x3 smoothing", &shadow_pcf);
		ImGui::TextWrapped("Sun map %ux%u, spot map %ux%u.", sun_shadow_size, sun_shadow_size,
		                   spot_shadow_size, spot_shadow_size);
		ImGui::PopID();
	}if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("point");	ImGui::Text("Lights: %d / %d", point_count, max_point_lights);	if (ImGui::Button("Add")) {
			if (point_count < max_point_lights) {
				initPointLight(point_count);
				selected_point = point_count;
				point_count++;
			}
		}
		ImGui::SameLine();
		if (ImGui::Button("Remove selected")) {
			if (point_count > 0) {
				for (int i = selected_point; i < point_count - 1; ++i) {
					point_lights[i] = point_lights[i + 1];
				}
				point_count--;
				if (selected_point >= point_count) {
					selected_point = point_count - 1;
				}
				if (selected_point < 0) {
					selected_point = 0;
				}
			}
		}	if (point_count > 1) {
			ImGui::SliderInt("Edit light", &selected_point, 0, point_count - 1);
		}	if (point_count > 0) {
			PointLight& p = point_lights[selected_point];		ImGui::SliderFloat3("Position", p.pos, -10.0f, 10.0f);
			ImGui::ColorEdit3("Color", p.color);
			ImGui::SliderFloat("Intensity", &p.intensity, 0.0f, 100.0f);
		}	ImGui::PopID();
	}if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("spot");	ImGui::Text("Lights: %d / %d", spot_count, max_spot_lights);	if (ImGui::Button("Add")) {
			if (spot_count < max_spot_lights) {
				initSpotLight(spot_count);
				selected_spot = spot_count;
				spot_count++;
			}
		}
		ImGui::SameLine();
		if (ImGui::Button("Remove selected")) {
			if (spot_count > 0) {
				for (int i = selected_spot; i < spot_count - 1; ++i) {
					spot_lights[i] = spot_lights[i + 1];
				}
				spot_count--;
				if (selected_spot >= spot_count) {
					selected_spot = spot_count - 1;
				}
				if (selected_spot < 0) {
					selected_spot = 0;
				}
			}
		}	if (spot_count > 1) {
			ImGui::SliderInt("Edit light", &selected_spot, 0, spot_count - 1);
		}	if (spot_count > 0) {
			SpotLight& s = spot_lights[selected_spot];		ImGui::SliderFloat3("Position", s.pos, -10.0f, 10.0f);
			ImGui::SliderFloat3("Direction", s.dir, -1.0f, 1.0f);
			ImGui::ColorEdit3("Color", s.color);
			ImGui::SliderFloat("Intensity", &s.intensity, 0.0f, 100.0f);
			ImGui::SliderFloat("Inner angle (deg)", &s.inner, 0.0f, 80.0f);
			ImGui::SliderFloat("Outer angle (deg)", &s.outer, 1.0f, 80.0f);		if (s.inner > s.outer) {
				s.inner = s.outer;
			}
		}	ImGui::PopID();
	}if (ImGui::CollapsingHeader("Objects")) {
		ImGui::Text("Objects on scene: %d / %d", object_count, max_objects);	if (ImGui::Button("Add object")) {
			if (object_count < max_objects) {
				initObject(object_count);
				selected = object_count;
				object_count++;
			}
		}
		ImGui::SameLine();
		if (ImGui::Button("Remove last")) {
			if (object_count > 1) {
				object_count--;
				if (selected >= object_count) {
					selected = object_count - 1;
				}
			}
		}	if (object_count > 1) {
			ImGui::SliderInt("Edit object", &selected, 0, object_count - 1);
		}	Object& o = objects[selected];	ImGui::SliderFloat3("Position", o.pos, -5.0f, 5.0f);
		ImGui::SliderFloat3("Rotation (deg)", o.rot, -180.0f, 180.0f);
		ImGui::SliderFloat3("Scale", o.scale, 0.1f, 3.0f);
		drawMaterial(o);
		ImGui::Checkbox("Follow trajectory", &o.follow);
		ImGui::SliderFloat("Phase (rad)", &o.phase, 0.0f, 2.0f * pi);	if (ImGui::Button("Reset object")) {
			initObject(selected);
		}
	}if (ImGui::CollapsingHeader("Floor")) {
		ImGui::PushID("floor");	ImGui::Checkbox("Show floor", &show_floor);
		ImGui::SliderFloat("Height", &floor_obj.pos[1], -5.0f, 1.0f);
		drawMaterial(floor_obj);	ImGui::PopID();
	}if (ImGui::CollapsingHeader("Animation")) {
		if (ImGui::Button(playing ? "Pause" : "Play")) {
			playing = !playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("Reset time")) {
			anim_time = 0.0f;
		}	ImGui::SliderFloat("Speed", &speed, 0.0f, 5.0f);
		ImGui::SliderFloat("Trajectory radius", &traj_radius, 0.0f, 4.0f);
		ImGui::SliderFloat("Trajectory height", &traj_height, 0.0f, 3.0f);
		ImGui::SliderInt("Frequency X", &freq_x, 1, 6);
		ImGui::SliderInt("Frequency Y", &freq_y, 1, 6);
		ImGui::SliderInt("Frequency Z", &freq_z, 1, 6);
		ImGui::SliderFloat("Spin (deg/s)", &spin, 0.0f, 360.0f);
	}ImGui::End();
}

void writeModel(int index, const Object& o) {
	auto& context = graphics::internal::context;ModelData data = {};
	makeMatrices(o, data.model, data.normal_matrix);for (int k = 0; k < 3; ++k) {
		data.albedo[k] = o.albedo[k];
		data.specular[k] = o.specular[k];
	}
	data.albedo[3] = o.vertex_colors ? 1.0f : 0.0f;
	data.specular[3] = o.shininess;vmaCopyMemoryToAllocation(context.allocator, &data, model_alloc,
	                          VkDeviceSize(index)*model_stride, sizeof(ModelData));
}

void writeScene(const Mat4& view_proj, const Mat4& sun_matrix, const Mat4& spot_matrix) {
	auto& context = graphics::internal::context;SceneData scene = {};
	scene.view_proj = view_proj;
	// ЛР4: матрицы света и параметры теней для основного шейдера
	scene.sun_shadow = sun_matrix;
	scene.spot_shadow = spot_matrix;
	scene.shadow_params[0] = sun_shadow_on ? 1.0f : 0.0f;
	scene.shadow_params[1] = (spot_shadow_on && spot_count > 0) ? 1.0f : 0.0f;
	scene.shadow_params[2] = float(spot_shadow_index);
	scene.shadow_params[3] = shadow_pcf ? 1.0f : 0.0f;for (int k = 0; k < 3; ++k) {
		scene.camera_pos[k] = cam_pos[k];
		scene.sun_color[k] = sun_color[k];
		scene.ambient[k] = ambient_color[k];
	}
	normalize3(sun_dir, scene.sun_dir);
	scene.sun_color[3] = sun_on ? sun_intensity : 0.0f;
	scene.ambient[3] = ambient_intensity;
	scene.point_count = point_count;
	scene.spot_count = spot_count;vmaCopyMemoryToAllocation(context.allocator, &scene, scene_alloc, 0, sizeof(SceneData));PointLightData points[max_point_lights] = {};
	for (int i = 0; i < point_count; ++i) {
		for (int k = 0; k < 3; ++k) {
			points[i].position[k] = point_lights[i].pos[k];
			points[i].color[k] = point_lights[i].color[k];
		}
		points[i].color[3] = point_lights[i].intensity;
	}if (point_count > 0) {
		vmaCopyMemoryToAllocation(context.allocator, points, point_alloc,
		                          0, sizeof(PointLightData) * point_count);
	}SpotLightData spots[max_spot_lights] = {};
	for (int i = 0; i < spot_count; ++i) {
		normalize3(spot_lights[i].dir, spots[i].direction);
		for (int k = 0; k < 3; ++k) {
			spots[i].position[k] = spot_lights[i].pos[k];
			spots[i].color[k] = spot_lights[i].color[k];
		}
		spots[i].color[3] = spot_lights[i].intensity;
		spots[i].angles[0] = std::cos(to_rad(spot_lights[i].inner));
		spots[i].angles[1] = std::cos(to_rad(spot_lights[i].outer));
	}if (spot_count > 0) {
		vmaCopyMemoryToAllocation(context.allocator, spots, spot_alloc,
		                          0, sizeof(SpotLightData) * spot_count);
	}
}

// ЛР4: барьер, переводящий изображение глубины из одного layout в другой.
// Он же ставит зависимость: ждём окончания src_stage, только потом разрешаем начаться dst_stage.
void depthBarrier(VkCommandBuffer cmd, VkImage image,
                  VkImageLayout old_layout, VkImageLayout new_layout,
                  VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                  VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
	VkImageMemoryBarrier barrier = {};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.srcAccessMask = src_access;
	barrier.dstAccessMask = dst_access;
	barrier.oldLayout = old_layout;
	barrier.newLayout = new_layout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT; // глубина, а не цвет
	barrier.subresourceRange.levelCount = 1;
	barrier.subresourceRange.layerCount = 1;
	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// ЛР4: рисует сцену в карту теней при помощи dynamic rendering (без VkRenderPass и VkFramebuffer).
// Если draw_scene == false, карта только очищается (глубина 1.0 = "препятствий нет"), чтобы изображение
// всё равно оказалось в layout SHADER_READ_ONLY_OPTIMAL, который ожидает дескриптор.
void renderShadowMap(VkCommandBuffer cmd, const ShadowMap& map, bool draw_scene) {
	// 1. Layout UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL: карта будет перезаписана целиком (loadOp = CLEAR),
	//    поэтому старое содержимое не нужно. Ждём, пока прошлый кадр дочитает карту во фрагментном шейдере.
	depthBarrier(cmd, map.image,
	             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
	             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
	             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	// 2. Начало динамического рендеринга: единственное вложение - глубина карты теней
	VkRenderingAttachmentInfo depth_attachment = {};
	depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	depth_attachment.imageView = map.view;
	depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE; // результат нужен позже, в основном проходе
	depth_attachment.clearValue.depthStencil = { 1.0f, 0 };

	VkRenderingInfo rendering_info = {};
	rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	rendering_info.renderArea = { { 0, 0 }, { map.size, map.size } };
	rendering_info.layerCount = 1;
	rendering_info.pDepthAttachment = &depth_attachment;

	vkCmdBeginRendering(cmd, &rendering_info);

	if (draw_scene) {
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

		const VkViewport viewport = { 0.0f, 0.0f, float(map.size), float(map.size), 0.0f, 1.0f };
		const VkRect2D scissor = { { 0, 0 }, { map.size, map.size } };
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		// смещение глубины: (constantFactor, depthBiasClamp, slopeFactor)
		vkCmdSetDepthBias(cmd, depth_bias_constant, 0.0f, depth_bias_slope);

		// set 0 - буфер с матрицей света этой карты (вместо буфера сцены)
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_layout,
		                        0, 1, &map.matrix_set, 0, nullptr);

		const VkDeviceSize vertex_offset = 0;
		vkCmdBindVertexBuffers(cmd, 0, 1, &cone_mesh.vertex_buffer, &vertex_offset);
		vkCmdBindIndexBuffer(cmd, cone_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT16);

		// Пол не рисуем: он только принимает тень (так на нём нет артефактов самозатенения).
		for (int i = 0; i < object_count; ++i) {
			const uint32_t offset = uint32_t(VkDeviceSize(i) * model_stride);
			// shadow.vert читает только матрицу модели, а какая именно текстура привязана - не важно,
			// поэтому берём любой набор (динамическое смещение выбирает нужную матрицу объекта)
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_layout,
			                        1, 1, &texture_sets[0], 1, &offset);
			vkCmdDrawIndexed(cmd, cone_mesh.index_count, 1, 0, 0, 0);
		}
	}

	vkCmdEndRendering(cmd);

	// 3. Layout DEPTH_STENCIL_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL: теперь карту читает фрагментный шейдер.
	//    Ждём конца тестов глубины (там карта дописывается) и только потом пускаем фрагментный шейдер.
	depthBarrier(cmd, map.image,
	             VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
	             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void drawMarker(VkCommandBuffer cmd, const Mat4& view_proj, const float pos[3], const float color[3]) {
	UnlitPush push = {};
	push.mvp = mat_mul(view_proj, mat_mul(mat_translate(pos[0], pos[1], pos[2]),
	                                      mat_scale(marker_size, marker_size, marker_size)));
	push.color[0] = color[0];
	push.color[1] = color[1];
	push.color[2] = color[2];
	push.color[3] = 1.0f;vkCmdPushConstants(cmd, unlit_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	                   0, sizeof(UnlitPush), &push);
	vkCmdDrawIndexed(cmd, cube_mesh.index_count, 1, 0, 0, 0);
}

}

bool initialize() {
	for (int i = 0; i < object_count; ++i) {
		initObject(i);
	}
	initFloor();for (int i = 0; i < point_count; ++i) {
		initPointLight(i);
	}
	for (int i = 0; i < spot_count; ++i) {
		initSpotLight(i);
	}if (!createUploadPool() || !createMeshes() || !createLineBuffer() ||
	    !createTextures() || !createShadowResources() /* ЛР4: до дескрипторов */ ||
	    !createDescriptors() || !createPipelines()) {
		shutdown();
		return false;
	}return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);// ЛР4: освобождаем ресурсы теней
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, shadow_pipeline_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, shadow_layout, nullptr);
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	shadow_pipeline = VK_NULL_HANDLE;
	shadow_pipeline_layout = VK_NULL_HANDLE;
	shadow_layout = VK_NULL_HANDLE;
	shadow_sampler = VK_NULL_HANDLE;
	destroyShadowMap(sun_shadow);
	destroyShadowMap(spot_shadow);
	vkDestroyPipeline(context.device, line_pipeline, nullptr);
	vkDestroyPipeline(context.device, unlit_pipeline, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, unlit_layout, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
	line_pipeline = VK_NULL_HANDLE;
	unlit_pipeline = VK_NULL_HANDLE;
	pipeline = VK_NULL_HANDLE;
	unlit_layout = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	model_layout = VK_NULL_HANDLE;
	scene_layout = VK_NULL_HANDLE;vmaDestroyBuffer(context.allocator,model_buffer,model_alloc);
    model_buffer=VK_NULL_HANDLE;model_alloc=nullptr;
    for(auto& texture:textures) {
        if(texture.view) vkDestroyImageView(context.device,texture.view,nullptr);
        if(texture.image) vmaDestroyImage(context.allocator,texture.image,texture.allocation);
        texture={};
    }
    if(texture_sampler) vkDestroySampler(context.device,texture_sampler,nullptr);
    texture_sampler=VK_NULL_HANDLE;
    if(upload_pool) vkDestroyCommandPool(context.device,upload_pool,nullptr);
    upload_pool=VK_NULL_HANDLE;vmaDestroyBuffer(context.allocator, spot_buffer, spot_alloc);
	vmaDestroyBuffer(context.allocator, point_buffer, point_alloc);
	vmaDestroyBuffer(context.allocator, scene_buffer, scene_alloc);
	spot_buffer = VK_NULL_HANDLE;
	spot_alloc = nullptr;
	point_buffer = VK_NULL_HANDLE;
	point_alloc = nullptr;
	scene_buffer = VK_NULL_HANDLE;
	scene_alloc = nullptr;vmaDestroyBuffer(context.allocator, line_buffer, line_alloc);
	line_buffer = VK_NULL_HANDLE;
	line_alloc = nullptr;destroyMesh(cube_mesh);
	destroyMesh(floor_mesh);
	destroyMesh(cone_mesh);
}

void update(double time) {
	float dt = float(time - last_time);
	last_time = time;if (dt < 0.0f) {
		dt = 0.0f;
	}
	if (dt > 0.1f) {
		dt = 0.1f;
	}
	if (playing) {
		anim_time += dt * speed;
	}moveCamera(dt);
	drawInterface();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;VkCommandBuffer cmd = fd.command_buffer;
	if (cmd == VK_NULL_HANDLE) {
		return;
	}const uint32_t width = context.swapchain_extent.width;
	const uint32_t height = context.swapchain_extent.height;
	const float aspect = (height > 0) ? float(width) / float(height) : 1.0f;const Mat4 proj = perspective ? mat_perspective(to_rad(fov), aspect, 0.1f, 100.0f)
	                              : mat_ortho(ortho_half_h, aspect, 0.1f, 100.0f);
	const Mat4 view = makeView();
	const Mat4 view_proj = mat_mul(proj, view);

	// ЛР4: матрицы источников света (с их точек зрения) и их запись в uniform буферы теневых проходов
	const Mat4 sun_matrix = makeSunMatrix();
	const int shadow_spot = (spot_count > 0) ? std::min(std::max(spot_shadow_index, 0), spot_count - 1) : 0;
	spot_shadow_index = shadow_spot; // удерживаем индекс в допустимых границах
	const Mat4 spot_matrix = (spot_count > 0) ? makeSpotMatrix(spot_lights[shadow_spot]) : mat_identity();
	vmaCopyMemoryToAllocation(context.allocator, &sun_matrix, sun_shadow.matrix_alloc, 0, sizeof(Mat4));
	vmaCopyMemoryToAllocation(context.allocator, &spot_matrix, spot_shadow.matrix_alloc, 0, sizeof(Mat4));

	writeScene(view_proj, sun_matrix, spot_matrix);for (int i = 0; i < object_count; ++i) {
		writeModel(i, objects[i]);
	}
	writeModel(floor_model, floor_obj);line_vertex_count = 0;
	if (show_lights && spot_count > 0) {
		std::vector<Vertex> lines;
		for (int i = 0; i < spot_count; ++i) {
			addSpotCone(lines, spot_lights[i]);
		}	line_vertex_count = uint32_t(lines.size());
		vmaCopyMemoryToAllocation(context.allocator, lines.data(), line_alloc,
		                          0, lines.size() * sizeof(Vertex));
	}const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};vkBeginCommandBuffer(cmd, &begin);

	// ЛР4: ПЕРВЫЙ этап кадра - рисуем карты теней (до основного render pass, так как dynamic rendering
	// и обычный render pass нельзя вкладывать друг в друга). Сначала солнце, затем прожектор.
	renderShadowMap(cmd, sun_shadow, sun_shadow_on);
	renderShadowMap(cmd, spot_shadow, spot_shadow_on && spot_count > 0);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = {{ 0.08f, 0.09f, 0.12f, 1.0f }};
	clear_values[1].depthStencil = { 1.0f, 0 };const VkRenderPassBeginInfo pass = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(width),
		.height = float(height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {
		.offset = { 0, 0 },
		.extent = context.swapchain_extent,
	};
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &scene_set, 0, nullptr);const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &cone_mesh.vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(cmd, cone_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT16);for (int i = 0; i < object_count; ++i) {
		const uint32_t offset=uint32_t(VkDeviceSize(i)*model_stride);
        const VkDescriptorSet set=texture_sets[objects[i].texture_id];
		vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,
                            1,1,&set,1,&offset);
        TexturePush push{anim_time,warp_strength,objects[i].animated_texture?1.0f:0.0f,0.0f};
        vkCmdPushConstants(cmd,pipeline_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(push),&push);
		vkCmdDrawIndexed(cmd, cone_mesh.index_count, 1, 0, 0, 0);
	}if (show_floor) {
		vkCmdBindVertexBuffers(cmd, 0, 1, &floor_mesh.vertex_buffer, &vertex_offset);
		vkCmdBindIndexBuffer(cmd, floor_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT16);
		const uint32_t offset=uint32_t(VkDeviceSize(floor_model)*model_stride);
        const VkDescriptorSet set=texture_sets[floor_obj.texture_id];
		vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,
                            1,1,&set,1,&offset);
        TexturePush push{anim_time,warp_strength,floor_obj.animated_texture?1.0f:0.0f,0.0f};
        vkCmdPushConstants(cmd,pipeline_layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(push),&push);
		vkCmdDrawIndexed(cmd, floor_mesh.index_count, 1, 0, 0, 0);
	}if (show_lights) {
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, unlit_pipeline);
		vkCmdBindVertexBuffers(cmd, 0, 1, &cube_mesh.vertex_buffer, &vertex_offset);
		vkCmdBindIndexBuffer(cmd, cube_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT16);	for (int i = 0; i < point_count; ++i) {
			drawMarker(cmd, view_proj, point_lights[i].pos, point_lights[i].color);
		}
		for (int i = 0; i < spot_count; ++i) {
			drawMarker(cmd, view_proj, spot_lights[i].pos, spot_lights[i].color);
		}	if (line_vertex_count > 0) {
			UnlitPush push = {};
			push.mvp = view_proj;
			push.color[0] = 1.0f;
			push.color[1] = 1.0f;
			push.color[2] = 1.0f;
			push.color[3] = 1.0f;		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
			vkCmdBindVertexBuffers(cmd, 0, 1, &line_buffer, &vertex_offset);
			vkCmdPushConstants(cmd, unlit_layout,
			                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(UnlitPush), &push);
			vkCmdDraw(cmd, line_vertex_count, 1, 0, 0);
		}
	}vkCmdEndRenderPass(cmd);vkEndCommandBuffer(cmd);
}

}
