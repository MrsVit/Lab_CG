#version 450

// Входные данные из вершинного шейдера
layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragColor;
layout(location = 3) in vec2 fragUV;
// ЛР4: положение точки в clip-пространстве света (до деления на w)
layout(location = 4) in vec4 fragSunShadow;
layout(location = 5) in vec4 fragSpotShadow;

// Выходной цвет пикселя
layout(location = 0) out vec4 outColor;

// Набор дескрипторов 0 - сцена (то же описание, что и в вершинном шейдере)
layout(set = 0, binding = 0) uniform Scene {
    mat4 view_proj;
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 ambient;
    int point_count;
    int spot_count;
    // ЛР4 (должно совпадать с cone.vert и со структурой SceneData в application.cpp)
    mat4 sun_shadow;
    mat4 spot_shadow;
    vec4 shadow_params; // x - тень солнца вкл, y - тень прожектора вкл, z - номер прожектора, w - PCF вкл
} scene;

// ЛР4: карты теней. sampler2DShadow = текстура глубины + сэмплер с включённым сравнением (compareOp LESS).
// texture() вместо цвета возвращает результат сравнения: 1.0 - свет, 0.0 - тень
// (при билинейной фильтрации - доля светлых из 4 соседних текселей).
layout(set = 0, binding = 3) uniform sampler2DShadow sun_shadow_map;
layout(set = 0, binding = 4) uniform sampler2DShadow spot_shadow_map;

// Набор дескрипторов 1 - модель
layout(set = 1, binding = 0) uniform Model {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
} obj;

// set 1: текстура конкретного материала; set 1 binding 0 остаётся модельным UBO.
layout(set = 1, binding = 1) uniform sampler2D albedo_texture;
// Флаги нетривиального сэмплирования передаём через push constants.
layout(push_constant) uniform TexturePush { vec4 params; } texture_push;

// Источники света лежат в storage буферах, размер массива в шейдере не задан:
// сколько источников использовать, говорят point_count и spot_count
struct PointLight {
    vec4 position;   // xyz - положение
    vec4 color;      // rgb - цвет, w - интенсивность
};

struct SpotLight {
    vec4 position;   // xyz - положение
    vec4 direction;  // xyz - куда светит
    vec4 color;      // rgb - цвет, w - интенсивность
    vec4 angles;     // x - косинус внутреннего угла, y - косинус внешнего угла
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} points;

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spots;

// Модель Блинна-Фонга для одного источника.
// n - нормаль, v - к камере, l - к источнику, light - цвет источника с учётом интенсивности
vec3 blinnPhong(vec3 n, vec3 v, vec3 l, vec3 light, vec3 albedo) {
    float diff = max(dot(n, l), 0.0);

    float spec = 0.0;
    if (diff > 0.0) {
        vec3 h = normalize(l + v);
        spec = pow(max(dot(n, h), 0.0), obj.specular.w);
    }

    return (albedo * diff + obj.specular.rgb * spec) * light;
}

// ЛР4: освещённость точки с точки зрения источника: 1.0 - свет, 0.0 - тень.
// light_pos - clip-координаты точки в пространстве света (вершинный шейдер уже умножил на матрицу света).
float shadowFactor(sampler2DShadow map, vec4 light_pos) {
    // Перспективное деление: clip -> NDC. Для ортографической проекции w = 1, для перспективной (прожектор) нет.
    vec3 p = light_pos.xyz / light_pos.w;

    // NDC xy лежит в [-1; 1], а текстурные координаты - в [0; 1].
    // Ось Y переворачивать не нужно: матрицы света построены с теми же соглашениями, что и камеры,
    // и карта теней рисовалась с обычным (не отражённым) viewport.
    vec2 uv = p.xy * 0.5 + 0.5;

    // Точка за пределами карты теней, за дальней/ближней плоскостью или позади прожектора - считаем освещённой.
    if (light_pos.w <= 0.0 || p.z < 0.0 || p.z > 1.0 ||
        uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 1.0;
    }

    // textureLod: уровень детализации задан явно (0), поэтому производные не нужны
    // и вызов безопасен в ветвлениях.
    if (scene.shadow_params.w < 0.5) {
        // z - глубина самой точки, она сравнивается со значением, которое записал свет
        return textureLod(map, vec3(uv, p.z), 0.0);
    }

    // PCF 3x3: усредняем результат сравнения по соседним текселям - край тени получается мягче
    vec2 texel = 1.0 / vec2(textureSize(map, 0));
    float sum = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            sum += textureLod(map, vec3(uv + vec2(x, y) * texel, p.z), 0.0);
        }
    }
    return sum / 9.0;
}

void main() {
    vec3 n = normalize(fragNormal);
    vec3 v = normalize(scene.camera_pos.xyz - fragPos);

    vec2 uv = fragUV;
    if (texture_push.params.z > 0.5) {
        // Волнообразное смещение координат меняется со временем.
        uv.x += texture_push.params.y * sin(16.0 * uv.y + 2.0 * texture_push.params.x);
        uv.y += texture_push.params.y * cos(14.0 * uv.x - 1.6 * texture_push.params.x);
    }
    vec3 texel = texture(albedo_texture, uv).rgb;
    if (texture_push.params.z > 0.5) {
        // Вторая выборка той же текстуры, но из других координат.
        vec3 shifted = texture(albedo_texture, uv * 1.5 + vec2(0.25, 0.1)).rgb;
        texel = mix(texel, shifted, 0.3);
        // Анимированная модуляция яркости.
        texel *= 0.85 + 0.15 * sin(3.0 * texture_push.params.x + uv.y * 12.0);
    }
    vec3 albedo = obj.albedo.rgb * texel;
    if (obj.albedo.w > 0.5) albedo *= fragColor;

    // рассеянный свет
    vec3 result = albedo * scene.ambient.rgb * scene.ambient.w;

    // направленный источник: направление одно для всей сцены, затухания нет
    vec3 sun_l = normalize(-scene.sun_dir.xyz);
    // ЛР4: тень отбрасывает только прямой свет солнца (рассеянный ambient в тени остаётся)
    float sun_visibility = 1.0;
    if (scene.shadow_params.x > 0.5) {
        sun_visibility = shadowFactor(sun_shadow_map, fragSunShadow);
    }
    result += blinnPhong(n, v, sun_l, scene.sun_color.rgb * scene.sun_color.w, albedo) * sun_visibility;

    // точечные источники, затухание по закону обратных квадратов
    for (int i = 0; i < scene.point_count; ++i) {
        vec3 to_light = points.lights[i].position.xyz - fragPos;
        float dist2 = max(dot(to_light, to_light), 0.0001);
        vec3 l = to_light * inversesqrt(dist2);

        vec3 light = points.lights[i].color.rgb * points.lights[i].color.w / dist2;
        result += blinnPhong(n, v, l, light, albedo);
    }

    // прожекторные источники: то же затухание и мягкий край освещённой области
    for (int i = 0; i < scene.spot_count; ++i) {
        vec3 to_light = spots.lights[i].position.xyz - fragPos;
        float dist2 = max(dot(to_light, to_light), 0.0001);
        vec3 l = to_light * inversesqrt(dist2);

        // косинус угла между осью прожектора и лучом к точке
        float cos_angle = dot(-l, normalize(spots.lights[i].direction.xyz));
        float cos_inner = spots.lights[i].angles.x;
        float cos_outer = spots.lights[i].angles.y;

        // 1 внутри внутреннего угла, 0 за внешним, между ними плавный переход
        float t = clamp((cos_angle - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
        float edge = t * t * (3.0 - 2.0 * t);

        vec3 light = spots.lights[i].color.rgb * spots.lights[i].color.w / dist2 * edge;

        // ЛР4: тень отбрасывает один выбранный прожектор (его номер лежит в shadow_params.z)
        float spot_visibility = 1.0;
        if (scene.shadow_params.y > 0.5 && i == int(scene.shadow_params.z)) {
            spot_visibility = shadowFactor(spot_shadow_map, fragSpotShadow);
        }
        result += blinnPhong(n, v, l, light, albedo) * spot_visibility;
    }

    outColor = vec4(result, 1.0);
}
