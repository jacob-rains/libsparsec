// test_vector.c: Source file defining unit and ensemble tests for Vectors.
//
// Copyright (C) 2026  Jacob Rains
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published
// by the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.
#include "test_common.h"

TestResult test_vector_print() {
    printf("test_vector_print()\n");
    Vector vector = Vector_zeros(10);
    Vector_print(&vector);

    Vector_free(&vector);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_dot() {
    printf("test_vector_dot()\n");
    const fp_t vector_1_array[] = { 2.345, 2.3, -0.3 };
    const fp_t vector_2_array[] = { -1.2, 3.33, -8 };
    Vector vector_1 = Vector_empty(3);
    Vector vector_2 = Vector_empty(3);
    Vector_copy_array(&vector_1, vector_1_array, ARRAY_SIZE(vector_1_array));
    Vector_copy_array(&vector_2, vector_2_array, ARRAY_SIZE(vector_2_array));
    const fp_t true_product = 2.345 * -1.2 + 2.3 * 3.33 + -.3 * -8;
    const fp_t test_product = Vector_dot(&vector_1, &vector_2);
    if (!is_close(true_product, test_product))
        return fail_test(__LINE__ - 1);

    Vector_free(&vector_1);
    Vector_free(&vector_2);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_norm() {
    printf("test_vector_norm()\n");
    const fp_t vector_array[] = { 2.345, 2.3, -0.3 };
    Vector vector = Vector_empty(3);
    Vector_copy_array(&vector, vector_array, ARRAY_SIZE(vector_array));
    const fp_t true_norm = 3.298336702036346;
    const fp_t test_norm = Vector_norm(&vector);
    if (!is_close(true_norm, test_norm))
        return fail_test(__LINE__ - 1);

    Vector_free(&vector);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_scale() {
    printf("test_vector_scale()\n");
    const fp_t vector_array[] = { 2.345, 2.3, -0.3 };
    Vector vector = Vector_empty(3);
    Vector_copy_array(&vector, vector_array, ARRAY_SIZE(vector_array));
    const fp_t before_norm = Vector_norm(&vector);
    const fp_t scalar = 2 * rand() - 1;
    Vector_scale(&vector, scalar);
    const fp_t after_norm = Vector_norm(&vector);
    if (!is_close(after_norm / before_norm, fabs(scalar)))
        return fail_test(__LINE__ - 1);

    Vector_free(&vector);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_normalize() {
    printf("test_vector_normalize()\n");
    const fp_t vector_array[] = { 2.345, 2.3, -0.3 };
    Vector vector = Vector_empty(3);
    Vector_copy_array(&vector, vector_array, ARRAY_SIZE(vector_array));
    Vector_normalize(&vector);
    const fp_t test_norm = Vector_norm(&vector);
    if (!is_close(test_norm, 1.0))
        return fail_test(__LINE__ - 1);

    Vector_free(&vector);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_set_zero() {
    printf("test_vector_set_zero()\n");
    const fp_t vector_array[] = { 2.345, 2.3, -0.3 };
    Vector vector = Vector_empty(3);
    Vector_copy_array(&vector, vector_array, ARRAY_SIZE(vector_array));
    if (Vector_norm(&vector) == 0) return fail_test(__LINE__);
    Vector_set_zero(&vector);
    if (Vector_norm(&vector) != 0) return fail_test(__LINE__);

    Vector_free(&vector);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_axby() {
    printf("test_vector_axby()\n");
    const fp_t coeff_1 = 3.14;
    const fp_t coeff_2 = -2.718;
    const fp_t vector_1_array[] = { 2.345, 2.3, -0.3 };
    const fp_t vector_2_array[] = { -1.2, 3.33, -8 };
    const fp_t true_result_array[] = {
        coeff_1 * vector_1_array[0] + coeff_2 * vector_2_array[0],
        coeff_1 * vector_1_array[1] + coeff_2 * vector_2_array[1],
        coeff_1 * vector_1_array[2] + coeff_2 * vector_2_array[2],
    };
    Vector vector_1 = Vector_empty(3);
    Vector vector_2 = Vector_empty(3);
    Vector test_result = Vector_empty(3);
    Vector true_result = Vector_empty(3);
    Vector_copy_array(&vector_1, vector_1_array, ARRAY_SIZE(vector_1_array));
    Vector_copy_array(&vector_2, vector_2_array, ARRAY_SIZE(vector_2_array));
    Vector_copy_array(&true_result, true_result_array, ARRAY_SIZE(true_result_array));

    Vector_axby(coeff_1, &vector_1, coeff_2, &vector_2, &test_result);
    if (!are_close(&true_result, &test_result))
        return fail_test(__LINE__ - 1);

    Vector_free(&vector_1);
    Vector_free(&vector_2);
    Vector_free(&true_result);
    Vector_free(&test_result);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

