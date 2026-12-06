#pragma once

#include <cmath>

struct Mat4 {
	float m[16];
};

constexpr float pi = 3.14159265f;

inline float to_rad(float deg) {
	return deg * pi / 180.0f;
}

inline Mat4 mat_identity() {
	Mat4 r = {};
	r.m[0] = 1.0f;
	r.m[5] = 1.0f;
	r.m[10] = 1.0f;
	r.m[15] = 1.0f;
	return r;
}


inline Mat4 mat_mul(const Mat4& a, const Mat4& b) {
	Mat4 r = {};
	for (int c = 0; c < 4; ++c) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k * 4 + row] * b.m[c * 4 + k];
			}
			r.m[c * 4 + row] = sum;
		}
	}
	return r;
}

// Сдвиг (линейный перенос) а вектор (x, y, z)
inline Mat4 mat_translate(float x, float y, float z) {
	Mat4 r = mat_identity();
	r.m[12] = x;
	r.m[13] = y;
	r.m[14] = z;
	return r;
}

// Растяжение по осb/ям
inline Mat4 mat_scale(float x, float y, float z) {
	Mat4 r = mat_identity();
	r.m[0] = x;
	r.m[5] = y;
	r.m[10] = z;
	return r;
}

// Повороты вокруг осей (угол передаём в радианах (выше есть функция перевода), правая тройка координат)
inline Mat4 mat_rotate_x(float a) {
	const float c = std::cos(a);
	const float s = std::sin(a);
	Mat4 r = mat_identity();
	r.m[5] = c;
	r.m[9] = -s;
	r.m[6] = s;
	r.m[10] = c;
	return r;
}

//тоже самое по у

inline Mat4 mat_rotate_y(float a) {
	const float c = std::cos(a);
	const float s = std::sin(a);
	Mat4 r = mat_identity();
	r.m[0] = c;
	r.m[8] = s;
	r.m[2] = -s;
	r.m[10] = c;
	return r;
}

//тоже самое но по z
inline Mat4 mat_rotate_z(float a) {
	const float c = std::cos(a);
	const float s = std::sin(a);
	Mat4 r = mat_identity();
	r.m[0] = c;
	r.m[4] = -s;
	r.m[1] = s;
	r.m[5] = c;
	return r;
}

// Перспективная проекция
// Камера смотрит вдоль -Z, глубина в спектре от 0 до й (где 0 - ближе).
// - поскольку у вулкана как и у питончика y направлена вниз
inline Mat4 mat_perspective(float fov_y, float aspect, float z_near, float z_far) {
	const float f = 1.0f / std::tan(fov_y / 2.0f);
	Mat4 r = {};
	r.m[0] = f / aspect;
	r.m[5] = -f;
	r.m[10] = z_far / (z_near - z_far);
	r.m[11] = -1.0f; 
	r.m[14] = z_near * z_far / (z_near - z_far);
	return r;
}


inline Mat4 mat_ortho(float half_h, float aspect, float z_near, float z_far) {
	const float half_w = half_h * aspect;
	Mat4 r = {};
	r.m[0] = 1.0f / half_w;
	r.m[5] = -1.0f / half_h;
	r.m[10] = -1.0f / (z_far - z_near);
	r.m[14] = -z_near / (z_far - z_near);
	r.m[15] = 1.0f;
	return r;
}

// ЛР4: матрица LookAt (вид из точки eye на точку center, up - примерное направление "вверх").
// Строки матрицы - оси новой системы координат (right, up, -forward), как и в makeView() камеры:
// наблюдатель смотрит вдоль -Z. Матрица хранится по столбцам: элемент (строка r, столбец c) = m[c*4+r].
inline Mat4 mat_look_at(const float eye[3], const float center[3], const float up[3]) {
	float f[3] = { center[0] - eye[0], center[1] - eye[1], center[2] - eye[2] };
	float fl = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
	f[0] /= fl; f[1] /= fl; f[2] /= fl;

	// s = f x up (ось "вправо")
	float s[3] = { f[1] * up[2] - f[2] * up[1],
	               f[2] * up[0] - f[0] * up[2],
	               f[0] * up[1] - f[1] * up[0] };
	float sl = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
	s[0] /= sl; s[1] /= sl; s[2] /= sl;

	// u = s x f (настоящая ось "вверх", перпендикулярная s и f)
	const float u[3] = { s[1] * f[2] - s[2] * f[1],
	                     s[2] * f[0] - s[0] * f[2],
	                     s[0] * f[1] - s[1] * f[0] };

	Mat4 r = mat_identity();
	r.m[0] = s[0];  r.m[4] = s[1];  r.m[8]  = s[2];
	r.m[1] = u[0];  r.m[5] = u[1];  r.m[9]  = u[2];
	r.m[2] = -f[0]; r.m[6] = -f[1]; r.m[10] = -f[2];
	r.m[12] = -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]);
	r.m[13] = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
	r.m[14] =  (f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2]);
	return r;
}
