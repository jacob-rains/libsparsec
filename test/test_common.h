// test_common.h: Header file defining useful functions and macros for the unit 
// tests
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
#ifndef TEST_COMMON_H_
#define TEST_COMMON_H_

#include "sparsec.h"
#include <math.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>

// printf format for fp_t
// Can be overridden
#ifndef FP_T_FMT
#define FP_T_FMT "%.15f"
#endif

#define CLOSE_TOL 1e-10
#define ANSI_COLOR_RED "\x1b[31m"
#define ANSI_COLOR_GREEN "\x1b[32m"
#define ANSI_COLOR_RESET "\x1b[0m"

#define ARRAY_SIZE(arr) sizeof(arr) / sizeof(arr[0])

typedef enum { PASS = 0, FAIL = 1 } TestResult;

static fp_t error_norm(const Vector* v_1, const Vector* v_2) {
    fp_t result = 0;
    for (idx_t v_i = 0; v_i < v_1->length; v_i++) {
        result += sqrt((v_1->array[v_i] - v_2->array[v_i]) 
                     * (v_1->array[v_i] - v_2->array[v_i]));
    }
    return result;
}

static void print_idx_t_array(const idx_t* array, const idx_t size) {
    printf("< ");
    if (size == 0) {
        printf(">\n");
        return;
    }
    for (idx_t i = 0; i < size - 1; i++) {
        printf("%zu, ", array[i]);
    }
    printf("%zu >\n", array[size - 1]);
}

static void print_fp_t_array(const fp_t* array, const idx_t size) {
    printf("< ");
    if (size == 0) {
        printf(">\n");
        return;
    }
    for (idx_t i = 0; i < size - 1; i++) {
        printf(FP_T_FMT ", ", array[i]);
    }
    printf(FP_T_FMT " >\n", array[size - 1]);
}

static bool is_close(const fp_t num_1, const fp_t num_2) {
    return fabs(num_1 - num_2) < CLOSE_TOL;
}

static bool are_close(const Vector* v_1, const Vector* v_2) {
    return error_norm(v_1, v_2) < CLOSE_TOL;
}

static TestResult fail_test(size_t line) {
    printf(ANSI_COLOR_RED "TEST FAILED ON LINE %zu\n" ANSI_COLOR_RESET, line);
    return FAIL;
}

#endif // TEST_COMMON_H_
