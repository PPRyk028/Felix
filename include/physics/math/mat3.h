#pragma once

#include "physics/math/vec3.h"

#include <cstddef>

namespace physics::math {

// Row-major storage, multiplying column vectors: result = M * v.
struct Mat3 {
    double elements[3][3] = {{1.0, 0.0, 0.0},
                             {0.0, 1.0, 0.0},
                             {0.0, 0.0, 1.0}};

    static constexpr Mat3 identity() { return {}; }
    static constexpr Mat3 zero() { return Mat3{{}}; }
    static constexpr Mat3 diagonal(Vec3 d) {
        return Mat3{{{d.x, 0.0, 0.0}, {0.0, d.y, 0.0}, {0.0, 0.0, d.z}}};
    }

    // Precondition: row and column are less than 3.
    constexpr double& operator()(std::size_t row, std::size_t column) {
        return elements[row][column];
    }
    constexpr double operator()(std::size_t row, std::size_t column) const {
        return elements[row][column];
    }
};

constexpr Vec3 operator*(const Mat3& m, Vec3 v) {
    return {m(0, 0) * v.x + m(0, 1) * v.y + m(0, 2) * v.z,
            m(1, 0) * v.x + m(1, 1) * v.y + m(1, 2) * v.z,
            m(2, 0) * v.x + m(2, 1) * v.y + m(2, 2) * v.z};
}

constexpr Mat3 operator*(const Mat3& a, const Mat3& b) {
    Mat3 result = Mat3::zero();
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            for (std::size_t k = 0; k < 3; ++k) {
                result(row, column) += a(row, k) * b(k, column);
            }
        }
    }
    return result;
}

constexpr Mat3 transpose(const Mat3& m) {
    Mat3 result = Mat3::zero();
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result(row, column) = m(column, row);
        }
    }
    return result;
}

} // namespace physics::math
