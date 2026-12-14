// test.c: Source file defining unit and ensemble tests for the library.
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
#include "sparsec.h"

#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define CLOSE_TOL 1e-10
#define ANSI_COLOR_RED "\x1b[31m"
#define ANSI_COLOR_GREEN "\x1b[32m"
#define ANSI_COLOR_RESET "\x1b[0m"

typedef enum { PASS = 0, FAIL = 1 } TestResult;
typedef TestResult(*test_fn)(void);

fp_t error_norm(const Vector* v_1, const Vector* v_2) {
    fp_t result = 0;
    for (idx_t v_i = 0; v_i < v_1->length; v_i++) {
        result += sqrt((v_1->array[v_i] - v_2->array[v_i]) 
                     * (v_1->array[v_i] - v_2->array[v_i]));
    }
    return result;
}

void print_idx_t_array(const idx_t* array, const size_t size) {
    printf("< ");
    if (size == 0) {
        printf(">\n");
        return;
    }
    for (size_t i = 0; i < size - 1; i++) {
        printf("%zu, ", array[i]);
    }
    printf("%zu >\n", array[size - 1]);
}

void print_fp_t_array(const fp_t* array, const size_t size) {
    printf("< ");
    if (size == 0) {
        printf(">\n");
        return;
    }
    for (size_t i = 0; i < size - 1; i++) {
        printf("%.15f, ", array[i]);
    }
    printf("%.15f >\n", array[size - 1]);
}

bool is_close(const fp_t num_1, const fp_t num_2) {
    return fabs(num_1 - num_2) < CLOSE_TOL;
}

bool are_close(const Vector* v_1, const Vector* v_2) {
    return error_norm(v_1, v_2) < CLOSE_TOL;
}

TestResult fail_test(size_t line) {
    printf(ANSI_COLOR_RED "TEST FAILED ON LINE %zu\n" ANSI_COLOR_RESET, line);
    return FAIL;
}

TestResult test_vector_print() {
    printf("test_vector_print()\n");
    Vector vector = Vector_zeros(10);
    Vector_print(&vector);

    Vector_deinit(&vector);
    
    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_dot() {
    printf("test_vector_dot()\n");
    const fp_t vector_1_array[] = { 2.345, 2.3, -0.3 };
    const fp_t vector_2_array[] = { -1.2, 3.33, -8 };
    Vector vector_1 = Vector_empty(3);
    Vector vector_2 = Vector_empty(3);
    Vector_copy_array(&vector_1, vector_1_array, 3);
    Vector_copy_array(&vector_2, vector_2_array, 3);
    const fp_t true_product = 2.345 * -1.2 + 2.3 * 3.33 + -.3 * -8;
    const fp_t test_product = Vector_dot(&vector_1, &vector_2);
    if (!is_close(true_product, test_product))
        return fail_test(__LINE__ - 1);

    Vector_deinit(&vector_1);
    Vector_deinit(&vector_2);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_vector_norm() {
    printf("test_vector_norm()\n");
    const fp_t vector_array[] = { 2.345, 2.3, -0.3 };
    Vector vector = Vector_empty(3);
    Vector_copy_array(&vector, vector_array, 3);
    const fp_t true_norm = 3.298336702036346;
    const fp_t test_norm = Vector_norm(&vector);
    if (!is_close(true_norm, test_norm))
        return fail_test(__LINE__ - 1);

    Vector_deinit(&vector);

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
    Vector_copy_array(&vector_1, vector_1_array, 3);
    Vector_copy_array(&vector_2, vector_2_array, 3);
    Vector_copy_array(&true_result, true_result_array, 3);

    Vector_axby(coeff_1, &vector_1, coeff_2, &vector_2, &test_result);
    if (!are_close(&true_result, &test_result))
        return fail_test(__LINE__ - 1);

    Vector_deinit(&vector_1);
    Vector_deinit(&vector_2);
    Vector_deinit(&true_result);
    Vector_deinit(&test_result);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coomatrix_get() {
    printf("test_coomatrix_get()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 24;

    COOMatrix coo_mat = COOMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71              18      2             ]
    //  [                -63          95        ]
    //  [        -97     -81      93            ]
    //  [                        -13            ]
    //  [     97  13                            ]
    //  [                                       ]
    //  [                                       ]
    //  [                -18                    ]
    //  [ 78 -38                  21            ]
    //  [                     19      92        ]
    //  [                                       ]
    //  [-32                      72  52        ]
    //  [                -21                    ]
    //  [                                       ]]
    const idx_t mat_rows[] = { 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 8, 9, 9, 9, 10, 10, 12, 12, 12, 13 };
    const idx_t mat_cols[] = { 4, 5, 7, 0, 4, 6, 4, 7, 2, 4, 6, 6, 1, 2, 4, 0, 1, 6, 5, 7, 0, 6, 7, 4 };
    const fp_t mat_data[] = { 52, 43, -77, 71, 18, 20, -63, 95, -97, -81, 93, -13, 97, 13, -18, 78, -38, 21, 19, 92, -32, 72, 52, -21 };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&coo_mat, mat_cols, nnz);
    COOMatrix_set_data(&coo_mat, mat_data, nnz);
    SparseMatrix sp_mat = coo_mat.sparse_matrix(&coo_mat);

    if (sp_mat.get(&sp_mat, 0, 4) != 52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 5) != 43) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 7) != -77) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 0) != 71) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 4) != 18) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 6) != 20) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 1) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 4) != -63) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 7) != 95) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 2) != -97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 4) != -81) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 6) != 93) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 8) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 6) != -13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 1) != 97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 2) != 13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 7) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 7) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 4) != -18) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 0) != 78) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 1) != -38) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 6) != 21) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 2) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 5) != 19) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 6) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 7) != 92) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 0) != -32) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 6) != 72) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 7) != 52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 13, 4) != -21) return fail_test(__LINE__);

    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csrmatrix_get() {
    printf("test_csrmatrix_get()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 24;

    CSRMatrix csr_mat = CSRMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71              18      2             ]
    //  [                -63          95        ]
    //  [        -97     -81      93            ]
    //  [                        -13            ]
    //  [     97  13                            ]
    //  [                                       ]
    //  [                                       ]
    //  [                -18                    ]
    //  [ 78 -38                  21            ]
    //  [                     19      92        ]
    //  [                                       ]
    //  [-32                      72  52        ]
    //  [                -21                    ]
    //  [                                       ]]
    const idx_t mat_rows[] = { 0, 3, 6, 8, 11, 12, 14, 14, 14, 15, 18, 20, 20, 23, 24, 24 };
    const idx_t mat_cols[] = { 4, 5, 7, 0, 4, 6, 4, 7, 2, 4, 6, 6, 1, 2, 4, 0, 1, 6, 5, 7, 0, 6, 7, 4 };
    const fp_t mat_data[] = { 52, 43, -77, 71, 18, 20, -63, 95, -97, -81, 93, -13, 97, 13, -18, 78, -38, 21, 19, 92, -32, 72, 52, -21 };
    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, nrows + 1);
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, nnz);
    CSRMatrix_set_data(&csr_mat, mat_data, nnz);
    SparseMatrix sp_mat = csr_mat.sparse_matrix(&csr_mat);

    if (sp_mat.get(&sp_mat, 0, 4) != 52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 5) != 43) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 7) != -77) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 8) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 0) != 71) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 4) != 18) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 6) != 20) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 1) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 4) != -63) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 6) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 7) != 95) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 2) != -97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 4) != -81) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 6) != 93) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 8) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 6) != -13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 1) != 97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 2) != 13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 9) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 2) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 6) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 4) != -18) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 0) != 78) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 1) != -38) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 6) != 21) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 5) != 19) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 6) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 7) != 92) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 0) != -32) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 6) != 72) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 7) != 52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 8) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 13, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 13, 4) != -21) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 14, 0) != 0) return fail_test(__LINE__);

    CSRMatrix_free(&csr_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_cscmatrix_get() {
    printf("test_cscmatrix_get()\n");
    idx_t nrows = 10;
    idx_t ncols = 15;
    idx_t nnz = 31;

    CSCMatrix csc_mat = CSCMatrix_init(nrows, ncols, nnz);
    // [[ 76                 -62                  98                ]
    //  [        -13                      79          78            ]
    //  [        -54          49      -3                 -52        ]
    //  [                 62             -37  23                    ]
    //  [    -74              72                  -6                ]
    //  [         38                 -85      98     -46 -21        ]
    //  [                 93     -35      3                         ]
    //  [         93                             -88                ]
    //  [  4 -59                     -47  42         -32            ]
    //  [                                                           ]]
    const idx_t mat_rows[] = { 0, 8, 4, 8, 1, 2, 5, 7, 3, 6, 0, 2, 4, 6, 2, 5, 8, 1, 3, 6, 8, 3, 5, 0, 4, 7, 1, 5, 8, 2, 5 };
    const idx_t mat_cols[] = { 0, 2, 4, 8, 8, 10, 13, 14, 17, 21, 23, 26, 29, 31, 31, 31 };
    const fp_t mat_data[] = { 
        76, 4, -74, -59, -13, -54,
        38, 93, 62, 93, -62, 49,
        72, -35, -3, -85, -47, 79,
        -37, 30, 42, 23, 98, 98,
        -6, -88, 78, -46, -32, -52, -21 
    };
    CSCMatrix_set_row_idx(&csc_mat, mat_rows, nnz);
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ncols + 1);
    CSCMatrix_set_data(&csc_mat, mat_data, nnz);
    SparseMatrix sp_mat = csc_mat.sparse_matrix(&csc_mat);

    if (sp_mat.get(&sp_mat, 0, 0) != 76) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 5) != -62) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 8) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 10) != 98) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 2) != -13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 4) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 8) != 79) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 11) != 78) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 12) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 2) != -54) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 5) != 49) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 7) != -3) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 9) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 12) != -52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 4) != 62) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 5) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 8) != -37) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 9) != 23) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 1) != -74) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 4) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 5) != 72) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 10) != -6) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 11) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 13) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 2) != 38) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 7) != -85) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 9) != 98) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 11) != -46) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 12) != -21) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 4) != 93) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 6) != -35) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 8) != 30) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 2) != 93) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 10) != -88) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 11) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 13) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 0) != 4) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 1) != -59) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 7) != -47) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 8) != 42) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 9) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 11) != -32) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 13) != 0) return fail_test(__LINE__);

    CSCMatrix_free(&csc_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csr_to_coo() {
    printf("test_csr_to_coo()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 24;

    CSRMatrix csr_mat = CSRMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71              18      2             ]
    //  [                -63          95        ]
    //  [        -97     -81      93            ]
    //  [                        -13            ]
    //  [     97  13                            ]
    //  [                                       ]
    //  [                                       ]
    //  [                -18                    ]
    //  [ 78 -38                  21            ]
    //  [                     19      92        ]
    //  [                                       ]
    //  [-32                      72  52        ]
    //  [                -21                    ]
    //  [                                       ]]
    const idx_t mat_rows[] = { 0, 3, 6, 8, 11, 12, 14, 14, 14, 15, 18, 20, 20, 23, 24, 24 };
    const idx_t mat_cols[] = { 4, 5, 7, 0, 4, 6, 4, 7, 2, 4, 6, 6, 1, 2, 4, 0, 1, 6, 5, 7, 0, 6, 7, 4 };
    const fp_t mat_data[] = { 52, 43, -77, 71, 18, 20, -63, 95, -97, -81, 93, -13, 97, 13, -18, 78, -38, 21, 19, 92, -32, 72, 52, -21 };
    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, nrows + 1);
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, nnz);
    CSRMatrix_set_data(&csr_mat, mat_data, nnz);
    COOMatrix coo_mat = CSR_to_COO(&csr_mat);
    CSRMatrix_free(&csr_mat);

    const idx_t true_coo_rows[] = { 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 8, 9, 9, 9, 10, 10, 12, 12, 12, 13 };
    const idx_t true_coo_cols[] = { 4, 5, 7, 0, 4, 6, 4, 7, 2, 4, 6, 6, 1, 2, 4, 0, 1, 6, 5, 7, 0, 6, 7, 4 };
    const fp_t true_coo_data[] = { 52, 43, -77, 71, 18, 20, -63, 95, -97, -81, 93, -13, 97, 13, -18, 78, -38, 21, 19, 92, -32, 72, 52, -21 };

    if (memcmp(coo_mat.row_idx, true_coo_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.col_idx, true_coo_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.data, true_coo_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);
    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coo_to_csr() {
    printf("test_coo_to_csr()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;

    COOMatrix coo_mat = COOMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71  58          18  86  2             ]
    //  [                -63 -66      95        ]
    //  [        -97     -81      93  15        ]
    //  [                 56     -13            ]
    //  [     97  13                            ]
    //  [                         77            ]
    //  [-63   9              33                ]
    //  [-66             -18   3     -45        ]
    //  [ 78 -38           5      21            ]
    //  [                     19  8   92        ]
    //  [                -97 -7   4    9        ]
    //  [-32                  36  72  52        ]
    //  [                -21  95                ]
    //  [                                       ]]
    const idx_t mat_rows[] = { 11, 1, 7, 3, 8, 6, 11, 3, 9, 9, 7, 13, 3, 7, 3, 0, 9, 2, 2, 11, 1, 1, 2, 10, 4, 0, 1, 5, 12, 12, 13, 8, 4, 12, 9, 0, 8, 11, 10, 8, 1, 12, 5, 10 };
    const idx_t mat_cols[] = { 4, 6, 5, 2, 7, 6, 5, 7, 4, 6, 0, 5, 4, 1, 6, 5, 0, 7, 4, 7, 0, 4, 5, 5, 4, 7, 1, 2, 0, 6, 4, 0, 6, 5, 1, 4, 5, 6, 6, 4, 5, 7, 1, 7 };
    const fp_t mat_data[] = { -97, 20, 33, -97, -45, 77, -70, 15, 5, 21, -63, 95, -81, 9, 93, 43, 78, 95, -63, 9, 71, 18, -66, 19, 56, -77, 58, 13, -32, 72, -21, -66, -13, 36, -38, 52, 3, 40, 80, -18, 86, 52, 97, 92 };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&coo_mat, mat_cols, nnz);
    COOMatrix_set_data(&coo_mat, mat_data, nnz);
    CSRMatrix csr_mat = COO_to_CSR(&coo_mat);
    COOMatrix_free(&coo_mat);

    const idx_t true_csr_rows[] = { 0, 3, 8, 11, 15, 17, 19, 20, 23, 27, 31, 34, 38, 42, 44, 44 };
    const idx_t true_csr_cols[] = { 4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7, 2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1, 5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6, 7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 };
    const fp_t true_csr_data[] = { 52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95, -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9, 33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80, 92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95 };

    if (memcmp(csr_mat.row_ptrs, true_csr_rows, (nrows + 1) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.col_idx, true_csr_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.data, true_csr_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSRMatrix_free(&csr_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csc_to_coo() {
    printf("test_csc_to_coo()\n");
    idx_t nrows = 10;
    idx_t ncols = 15;
    idx_t nnz = 31;

    CSCMatrix csc_mat = CSCMatrix_init(nrows, ncols, nnz);
    // [[ 76                 -62                  98                ]
    //  [        -13                      79          78            ]
    //  [        -54          49      -3                 -52        ]
    //  [                 62             -37  23                    ]
    //  [    -74              72                  -6                ]
    //  [         38                 -85      98     -46 -21        ]
    //  [                 93     -35      3                         ]
    //  [         93                             -88                ]
    //  [  4 -59                     -47  42         -32            ]
    //  [                                                           ]]
    const idx_t mat_rows[] = { 0, 8, 4, 8, 1, 2, 5, 7, 3, 6, 0, 2, 4, 6, 2, 5, 8, 1, 3, 6, 8, 3, 5, 0, 4, 7, 1, 5, 8, 2, 5 };
    const idx_t mat_cols[] = { 0, 2, 4, 8, 8, 10, 13, 14, 17, 21, 23, 26, 29, 31, 31, 31 };
    const fp_t mat_data[] = {
        76, 4, -74, -59, -13, -54,
        38, 93, 62, 93, -62, 49,
        72, -35, -3, -85, -47, 79,
        -37, 30, 42, 23, 98, 98,
        -6, -88, 78, -46, -32, -52, -21
    };
    CSCMatrix_set_row_idx(&csc_mat, mat_rows, nnz);
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ncols + 1);
    CSCMatrix_set_data(&csc_mat, mat_data, nnz);
    COOMatrix coo_mat = CSC_to_COO(&csc_mat);
    CSCMatrix_free(&csc_mat);

    const idx_t true_coo_rows[] = { 0, 8, 4, 8, 1, 2, 5, 7, 3, 6, 0, 2, 4, 6, 2, 5, 8, 1, 3, 6, 8, 3, 5, 0, 4, 7, 1, 5, 8, 2, 5 };
    const idx_t true_coo_cols[] = { 0, 0, 1, 1, 2, 2, 2, 2, 4, 4, 5, 5, 5, 6, 7, 7, 7, 8, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12 };
    const fp_t true_coo_data[] = { 
        76, 4, -74, -59, -13, -54,
        38, 93, 62, 93, -62, 49,
        72, -35, -3, -85, -47, 79,
        -37, 30, 42, 23, 98, 98,
        -6, -88, 78, -46, -32, -52, -21 
    };

    if (memcmp(coo_mat.row_idx, true_coo_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.col_idx, true_coo_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.data, true_coo_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);
    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coo_to_csc() {
    printf("test_coo_to_csc()\n");
    idx_t nrows = 10;
    idx_t ncols = 15;
    idx_t nnz = 52;

    COOMatrix coo_mat = COOMatrix_init(nrows, ncols, nnz);
    // [[ 76              61 -62                  98      18        ]
    //  [        -13          88          79  34 -82  78            ]
    //  [-11  15 -54          49      -3                 -52        ]
    //  [        -81      62  54         -37  23          45        ]
    //  [    -74              72                  -6 -56            ]
    //  [         38      25     -4  -85      98     -46 -21        ]
    //  [         78      93     -35 -95  3                         ]
    //  [         93             -87 -47 -53     -88                ]
    //  [  4 -59             -96 -67 -47  42 -57     -32            ]
    //  [                                                           ]]
    const idx_t mat_rows[] = { 6, 3, 0, 5, 4, 3, 7, 5, 1, 3, 6, 3, 5, 7, 2, 2, 2, 3, 5, 8, 8, 8, 6, 5, 8, 4, 8, 1, 1, 6, 7, 0, 3, 0, 4, 4, 1, 6, 5, 8, 2, 2, 7, 1, 8, 2, 5, 1, 7, 0, 8, 0 };
    const idx_t mat_cols[] = { 4, 2, 0, 12, 10, 4, 10, 4, 5, 12, 6, 5, 6, 8, 0, 12, 1, 8, 9, 8, 7, 0, 7, 7, 5, 11, 6, 2, 9, 8, 7, 12, 9, 10, 1, 5, 8, 2, 11, 9, 5, 2, 2, 10, 11, 7, 2, 11, 6, 4, 1, 5 };
    const fp_t mat_data[] = { 93, -81, 76, -21, -6, 62, -88, 25, 88, 45, -35, 54, -40, -53, -11, -52, 15, -37, 98, 42, -47, 4, -95, -85, -96, -56, -67, -13, 34, 30, -47, 18, 23, 98, -74, 72, 79, 78, -46, -57, 49, -54, 93, -82, -32, -3, 38, 78, -87, 61, -59, -62 };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&coo_mat, mat_cols, nnz);
    COOMatrix_set_data(&coo_mat, mat_data, nnz);
    CSCMatrix csc_mat = COO_to_CSC(&coo_mat);
    COOMatrix_free(&coo_mat);

    const idx_t true_csc_rows[] = { 0, 2, 8, 2, 4, 8, 1, 2, 3, 5, 6, 7, 0, 3, 5, 6, 0, 1, 2, 3, 4, 8, 5, 6, 7, 8, 2, 5, 6, 7, 8, 1, 3, 6, 7, 8, 1, 3, 5, 8, 0, 1, 4, 7, 1, 4, 5, 8, 0, 2, 3, 5 };
    const idx_t true_csc_cols[] = { 0, 3, 6, 12, 12, 16, 22, 26, 31, 36, 40, 44, 48, 52, 52, 52 };
    const fp_t true_csc_data[] = { 76, -11, 4, 15, -74, -59, -13, -54, -81, 38, 78, 93, 61, 62, 25, 93, -62, 88, 49, 54, 72, -96, -40, -35, -87, -67, -3, -85, -95, -47, -47, 79, -37, 30, -53, 42, 34, 23, 98, -57, 98, -82, -6, -88, 78, -56, -46, -32, 18, -52, 45, -21 };

    if (memcmp(csc_mat.row_idx, true_csc_rows, nnz * sizeof(idx_t)) != 0) return fail_test (__LINE__);
    if (memcmp(csc_mat.col_ptrs, true_csc_cols, (ncols + 1) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.data, true_csc_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSCMatrix_free(&csc_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csr_to_csc() {
    printf("test_csr_to_csc()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;

    CSRMatrix csr_mat = CSRMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71  58          18  86  2             ]
    //  [                -63 -66      95        ]
    //  [        -97     -81      93  15        ]
    //  [                 56     -13            ]
    //  [     97  13                            ]
    //  [                         77            ]
    //  [-63   9              33                ]
    //  [-66             -18   3     -45        ]
    //  [ 78 -38           5      21            ]
    //  [                     19  8   92        ]
    //  [                -97 -7   4    9        ]
    //  [-32                  36  72  52        ]
    //  [                -21  95                ]
    //  [                                       ]]
    const idx_t mat_rows[] = { 0, 3, 8, 11, 15, 17, 19, 20, 23, 27, 31, 34, 38, 42, 44, 44 };
    const idx_t mat_cols[] = { 4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7, 2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1, 5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6, 7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 };
    const fp_t mat_data[] = { 52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95, -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9, 33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80, 92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95 };
    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, nrows + 1);
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, nnz);
    CSRMatrix_set_data(&csr_mat, mat_data, nnz);
    CSCMatrix csc_mat = CSR_to_CSC(&csr_mat);
    CSRMatrix_free(&csr_mat);

    const idx_t true_csc_rows[] = { 1, 7, 8, 9, 12, 1, 5, 7, 9, 3, 5, 0, 1, 2, 3, 4, 8, 9, 11, 13, 0, 1, 2, 7, 8, 10, 11, 12, 13, 1, 3, 4, 6, 9, 10, 11, 12, 0, 2, 3, 8, 10, 11, 12 };
    const idx_t true_csc_cols[] = { 0, 5, 9, 11, 11, 20, 29, 37, 44, 44, 44 };
    const fp_t true_csc_data[] = { 71, -63, -66, 78, -32, 58, 97, 9, -38, -97, 13, 52, 18, -63, -81, 56, -18, 5, -97, -21, 43, 86, -66, 33, 3, 19, -70, 36, 95, 20, 93, -13, 77, 21, 80, 40, 72, -77, 95, 15, -45, 92, 9, 52 };

    if (memcmp(csc_mat.row_idx, true_csc_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.col_ptrs, true_csc_cols, (ncols + 1) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.data, true_csc_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSCMatrix_free(&csc_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csc_to_csr() {
    printf("test_csc_to_csr()\n");
    idx_t nrows = 10;
    idx_t ncols = 15;
    idx_t nnz = 52;

    CSCMatrix csc_mat = CSCMatrix_init(nrows, ncols, nnz);
    // [[ 76              61 -62                  98      18        ]
    //  [        -13          88          79  34 -82  78            ]
    //  [-11  15 -54          49      -3                 -52        ]
    //  [        -81      62  54         -37  23          45        ]
    //  [    -74              72                  -6 -56            ]
    //  [         38      25     -4  -85      98     -46 -21        ]
    //  [         78      93     -35 -95  3                         ]
    //  [         93             -87 -47 -53     -88                ]
    //  [  4 -59             -96 -67 -47  42 -57     -32            ]
    //  [                                                           ]]
    const idx_t mat_rows[] = { 0, 2, 8, 2, 4, 8, 1, 2, 3, 5, 6, 7, 0, 3, 5, 6, 0, 1, 2, 3, 4, 8, 5, 6, 7, 8, 2, 5, 6, 7, 8, 1, 3, 6, 7, 8, 1, 3, 5, 8, 0, 1, 4, 7, 1, 4, 5, 8, 0, 2, 3, 5 };
    const idx_t mat_cols[] = { 0, 3, 6, 12, 12, 16, 22, 26, 31, 36, 40, 44, 48, 52, 52, 52 };
    const fp_t mat_data[] = { 76, -11, 4, 15, -74, -59, -13, -54, -81, 38, 78, 93, 61, 62, 25, 93, -62, 88, 49, 54, 72, -96, -40, -35, -87, -67, -3, -85, -95, -47, -47, 79, -37, 30, -53, 42, 34, 23, 98, -57, 98, -82, -6, -88, 78, -56, -46, -32, 18, -52, 45, -21 };
    CSCMatrix_set_row_idx(&csc_mat, mat_rows, nnz);
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ncols + 1);
    CSCMatrix_set_data(&csc_mat, mat_data, nnz);
    CSRMatrix csr_mat = CSC_to_CSR(&csc_mat);
    CSCMatrix_free(&csc_mat);

    const idx_t true_csr_rows[] = { 0, 5, 11, 17, 23, 27, 34, 39, 44, 52, 52 };
    const idx_t true_csr_cols[] = { 0, 4, 5, 10, 12, 2, 5, 8, 9, 10, 11, 0, 1, 2, 5, 7, 12, 2, 4, 5, 8, 9, 12, 1, 5, 10, 11, 2, 4, 6, 7, 9, 11, 12, 2, 4, 6, 7, 8, 2, 6, 7, 8, 10, 0, 1, 5, 6, 7, 8, 9, 11 };
    const fp_t true_csr_data[] = { 76, 61, -62, 98, 18, -13, 88, 79, 34, -82, 78, -11, 15, -54, 49, -3, -52, -81, 62, 54, -37, 23, 45, -74, 72, -6, -56, 38, 25, -40, -85, 98, -46, -21, 78, 93, -35, -95, 30, 93, -87, -47, -53, -88, 4, -59, -96, -67, -47, 42, -57, -32 };

    if (memcmp(csr_mat.row_ptrs, true_csr_rows, (nrows + 1) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.col_idx, true_csr_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.data, true_csr_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSRMatrix_free(&csr_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coo_sort_row() {
    printf("test_coo_sort_row()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;

    COOMatrix coo_mat = COOMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71  58          18  86  2             ]
    //  [                -63 -66      95        ]
    //  [        -97     -81      93  15        ]
    //  [                 56     -13            ]
    //  [     97  13                            ]
    //  [                         77            ]
    //  [-63   9              33                ]
    //  [-66             -18   3     -45        ]
    //  [ 78 -38           5      21            ]
    //  [                     19  8   92        ]
    //  [                -97 -7   4    9        ]
    //  [-32                  36  72  52        ]
    //  [                -21  95                ]
    //  [                                       ]]
    const idx_t mat_rows[] = {
        11, 1, 11, 10, 4, 3, 8, 1, 7, 9, 8,
        2, 4, 9, 10, 7, 3, 11, 12, 5, 11, 1,
        0, 0, 8, 8, 0, 1, 6, 10, 1, 3, 12,
        5, 3, 2, 2, 13, 12, 7, 9, 13, 9, 12
    };
    const idx_t mat_cols[] = {
        4, 0, 7, 7, 6, 6, 0, 6, 5, 1, 4,
        5, 4, 6, 6, 0, 7, 6, 5, 1, 5, 1,
        4, 5, 5, 7, 7, 5, 6, 5, 4, 4, 6,
        2, 2, 4, 7, 4, 0, 1, 0, 5, 4, 7
    };
    const fp_t mat_data[] = { 
        -97, 71, 9, 92, -13, 93, -66, 20, 33, -38, -18,
        -66, 56, 21, 80, -63, 15, 40, 36, 97, -70, 58,
        52, 43, 3, -45, -77, 86, 77, 19, 18, -81, 72,
        13, -97, -63, 95, -21, -32, 9, 78, 95, 5, 52
    };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&coo_mat, mat_cols, nnz);
    COOMatrix_set_data(&coo_mat, mat_data, nnz);

    COOMatrix_sort_by_row(&coo_mat);

    const idx_t sorted_coo_rows[] = { 
        0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 5, 5, 6, 7, 7,
        7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10,
        10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13
    };
    const idx_t sorted_coo_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 
    };
    const fp_t sorted_coo_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95
    };

    if (memcmp(coo_mat.row_idx, sorted_coo_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.col_idx, sorted_coo_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.data, sorted_coo_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coo_sort_col() {
    printf("test_coo_sort_col()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;

    COOMatrix coo_mat = COOMatrix_init(nrows, ncols, nnz);
    // [[                 52  43     -77        ]
    //  [ 71  58          18  86  2             ]
    //  [                -63 -66      95        ]
    //  [        -97     -81      93  15        ]
    //  [                 56     -13            ]
    //  [     97  13                            ]
    //  [                         77            ]
    //  [-63   9              33                ]
    //  [-66             -18   3     -45        ]
    //  [ 78 -38           5      21            ]
    //  [                     19  8   92        ]
    //  [                -97 -7   4    9        ]
    //  [-32                  36  72  52        ]
    //  [                -21  95                ]
    //  [                                       ]]
    const idx_t mat_rows[] = { 
        11, 1, 11, 10, 4, 3, 8, 1, 7, 9, 8,
        2, 4, 9, 10, 7, 3, 11, 12, 5, 11, 1,
        0, 0, 8, 8, 0, 1, 6, 10, 1, 3, 12,
        5, 3, 2, 2, 13, 12, 7, 9, 13, 9, 12
    };
    const idx_t mat_cols[] = { 
        4, 0, 7, 7, 6, 6, 0, 6, 5, 1, 4,
        5, 4, 6, 6, 0, 7, 6, 5, 1, 5, 1,
        4, 5, 5, 7, 7, 5, 6, 5, 4, 4, 6,
        2, 2, 4, 7, 4, 0, 1, 0, 5, 4, 7
    };
    const fp_t mat_data[] = {
        -97, 71, 9, 92, -13, 93, -66, 20, 33, -38, -18,
        -66, 56, 21, 80, -63, 15, 40, 36, 97, -70, 58,
        52, 43, 3, -45, -77, 86, 77, 19, 18, -81, 72,
        13, -97, -63, 95, -21, -32, 9, 78, 95, 5, 52
    };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&coo_mat, mat_cols, nnz);
    COOMatrix_set_data(&coo_mat, mat_data, nnz);

    COOMatrix_sort_by_col(&coo_mat);

    const idx_t sorted_coo_rows[] = {
        1, 7, 8, 9, 12, 1, 5, 7, 9, 3, 5,
        0, 1, 2, 3, 4, 8, 9, 11, 13, 0, 1,
        2, 7, 8, 10, 11, 12, 13, 1, 3, 4, 6,
        9, 10, 11, 12, 0, 2, 3, 8, 10, 11, 12
    };
    const idx_t sorted_coo_cols[] = {
        0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5,
        5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6,
        6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7
    };
    const fp_t sorted_coo_data[] = {
        71, -63, -66, 78, -32, 58, 97, 9, -38, -97, 13,
        52, 18, -63, -81, 56, -18, 5, -97, -21, 43, 86,
        -66, 33, 3, 19, -70, 36, 95, 20, 93, -13, 77,
        21, 80, 40, 72, -77, 95, 15, -45, 92, 9, 52
    };

    if (memcmp(coo_mat.row_idx, sorted_coo_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.col_idx, sorted_coo_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.data, sorted_coo_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_jacobi_preconditioner() {
    printf("test_jacobi_preconditioner()\n");
    idx_t nrows = 6;
    idx_t ncols = 6;
    idx_t nnz = 7;

    // Initialize CSR Matrix
    CSRMatrix mat = CSRMatrix_init(nrows, ncols, nnz);
    // [1   |  3     ]
    // [  2 |        ]
    // [----+--------] // Intentional blank line
    // [    | -1     ]
    // [    |    3   ]
    // [    |    9  3]
    //      ^ Intentional blank column
    const idx_t mat_rows[] = { 0, 2, 3, 3, 4, 5, 7 };
    const idx_t mat_cols[] = { 0, 3, 1, 3, 4, 4, 5 };
    const fp_t mat_data[] = { 1, 3, 2, -1, 3, 9, 3 };

    // Copy data to CSR Matrix
    CSRMatrix_set_row_ptrs(&mat, mat_rows, nrows + 1);
    CSRMatrix_set_col_idx(&mat, mat_cols, nnz);
    CSRMatrix_set_data(&mat, mat_data, nnz);

    // Get SparseMatrix interface from CSRMatrix
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize Jacobi Preconditioner
    JacobiPreconditioner jacobi_precon = JacobiPreconditioner_init(&sp_mat);

    // Get preconditioner interface
    Preconditioner precon = jacobi_precon.preconditioner(&jacobi_precon);

    // Initialize input vector
    Vector in_vec = Vector_zeros(nrows);
    const fp_t in_vec_data[] = { 1, 2, 0, -1, 3, 3 };
    Vector_copy_array(&in_vec, in_vec_data, nrows);

    // Initialize true result for testing
    Vector true_precon_vec = Vector_zeros(nrows);
    const fp_t true_precon_vec_data[] = { 1, 1, 0, -1, 1, 1 };
    Vector_copy_array(&true_precon_vec, true_precon_vec_data, nrows);

    // Compute preconditioner from matrix
    precon.compute_preconditioner(&precon, &sp_mat);
    // Precondition input vector
    precon.precondition(&precon, &in_vec, &in_vec);

    // Test equality
    if (!are_close(&in_vec, &true_precon_vec)) return fail_test(__LINE__);

    // Free memory
    Vector_deinit(&in_vec);
    Vector_deinit(&true_precon_vec);
    JacobiPreconditioner_free(&jacobi_precon);
    CSRMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coomatrix_matvecs() {
    printf("test_coomatrix_matvecs()\n");
    idx_t nrows = 8;
    idx_t ncols = 6;
    idx_t nnz = 7;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [1   |  3     ]
    // [  2 |        ]
    // [----+--------] // Intentional blank line
    // [    | -1     ]
    // [    |    3   ]
    // [    |    9  3]
    // [----+--------] // Intentional blank bottom lines
    // [----+--------]
    //      ^ Intentional blank column
    const idx_t mat_rows[] = { 0, 0, 1, 3, 4, 5, 5 };
    const idx_t mat_cols[] = { 0, 3, 1, 3, 4, 4, 5 };
    const fp_t mat_data[] = { 1, 3, 2, -1, 3, 9, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    Vector in_vector = Vector_empty(ncols);
    Vector in_vector_transpose = Vector_empty(nrows);
    Vector out_vector = Vector_empty(nrows);
    Vector out_vector_transpose = Vector_empty(ncols);
    Vector out_vector_true = Vector_empty(nrows);
    Vector out_vector_transpose_true = Vector_empty(ncols);
    const fp_t in_data[] = { 1, -1, 5, -2, 3, 2 };
    const fp_t out_data_true[] = { -5, -2, 0, 2, 9, 33, 0, 0 };
    const fp_t in_data_transpose[] = { 1, -2, -4, -6, -9, -6, 3, 10 };
    const fp_t out_data_transpose_true[] = { 1, -4, 0, 9, -81, -18 };
    Vector_copy_array(&in_vector, in_data, ncols);
    Vector_copy_array(&in_vector_transpose, in_data_transpose, nrows);
    Vector_copy_array(&out_vector_true, out_data_true, nrows);
    Vector_copy_array(&out_vector_transpose_true, out_data_transpose_true, ncols);

    if (sp_mat.matvec(&sp_mat, &in_vector, &out_vector) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector, &out_vector_true)) return fail_test(__LINE__);
    if (sp_mat.transpose_matvec(&sp_mat, &in_vector_transpose, &out_vector_transpose) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector_transpose, &out_vector_transpose_true)) return fail_test(__LINE__);

    Vector_deinit(&in_vector);
    Vector_deinit(&out_vector);
    Vector_deinit(&out_vector_true);
    Vector_deinit(&out_vector_transpose_true);
    Vector_deinit(&in_vector_transpose);
    Vector_deinit(&out_vector_transpose);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csrmatrix_matvecs() {
    printf("test_csrmatrix_matvecs()\n");
    idx_t nrows = 8;
    idx_t ncols = 6;
    idx_t nnz = 7;

    CSRMatrix mat = CSRMatrix_init(nrows, ncols, nnz);
    // [1   |  3     ]
    // [  2 |        ]
    // [----+--------] // Intentional blank line
    // [    | -1     ]
    // [    |    3   ]
    // [    |    9  3]
    // [----+--------] // Intentional blank bottom lines
    // [----+--------]
    //      ^ Intentional blank column
    const idx_t mat_rows[] = { 0, 2, 3, 3, 4, 5, 7, 7, 7 };
    const idx_t mat_cols[] = { 0, 3, 1, 3, 4, 4, 5 };
    const fp_t mat_data[] = { 1, 3, 2, -1, 3, 9, 3 };
    CSRMatrix_set_row_ptrs(&mat, mat_rows, nrows + 1);
    CSRMatrix_set_col_idx(&mat, mat_cols, nnz);
    CSRMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    Vector in_vector = Vector_empty(ncols);
    Vector in_vector_transpose = Vector_empty(nrows);
    Vector out_vector = Vector_empty(nrows);
    Vector out_vector_transpose = Vector_empty(ncols);
    Vector out_vector_true = Vector_empty(nrows);
    Vector out_vector_transpose_true = Vector_empty(ncols);
    const fp_t in_data[] = { 1, -1, 5, -2, 3, 2 };
    const fp_t out_data_true[] = { -5, -2, 0, 2, 9, 33, 0, 0 };
    const fp_t in_data_transpose[] = { 1, -2, -4, -6, -9, -6, 3, 10 };
    const fp_t out_data_transpose_true[] = { 1, -4, 0, 9, -81, -18 };
    Vector_copy_array(&in_vector, in_data, ncols);
    Vector_copy_array(&in_vector_transpose, in_data_transpose, nrows);
    Vector_copy_array(&out_vector_true, out_data_true, nrows);
    Vector_copy_array(&out_vector_transpose_true, out_data_transpose_true, ncols);

    if (sp_mat.matvec(&sp_mat, &in_vector, &out_vector) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector, &out_vector_true)) return fail_test(__LINE__);
    if (sp_mat.transpose_matvec(&sp_mat, &in_vector_transpose, &out_vector_transpose) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector_transpose, &out_vector_transpose_true)) return fail_test(__LINE__);

    Vector_deinit(&in_vector);
    Vector_deinit(&out_vector);
    Vector_deinit(&out_vector_true);
    Vector_deinit(&out_vector_transpose_true);
    Vector_deinit(&in_vector_transpose);
    Vector_deinit(&out_vector_transpose);
    CSRMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_cscmatrix_matvecs() {
    printf("test_cscmatrix_matvecs()\n");
    idx_t nrows = 8;
    idx_t ncols = 6;
    idx_t nnz = 7;

    CSCMatrix mat = CSCMatrix_init(nrows, ncols, nnz);
    // [1   |  3     ]
    // [  2 |        ]
    // [----+--------] // Intentional blank line
    // [    | -1     ]
    // [    |    3   ]
    // [    |    9  3]
    // [----+--------] // Intentional blank bottom lines
    // [----+--------]
    //      ^ Intentional blank column
    const idx_t mat_rows[] = { 0, 1, 0, 3, 4, 5, 5 };
    const idx_t mat_cols[] = { 0, 1, 2, 2, 4, 6, 7 };
    const fp_t mat_data[] = { 1, 2, 3, -1, 3, 9, 3 };
    CSCMatrix_set_row_idx(&mat, mat_rows, nnz);
    CSCMatrix_set_col_ptrs(&mat, mat_cols, ncols + 1);
    CSCMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    Vector in_vector = Vector_empty(ncols);
    Vector in_vector_transpose = Vector_empty(nrows);
    Vector out_vector = Vector_empty(nrows);
    Vector out_vector_transpose = Vector_empty(ncols);
    Vector out_vector_true = Vector_empty(nrows);
    Vector out_vector_transpose_true = Vector_empty(ncols);
    const fp_t in_data[] = { 1, -1, 5, -2, 3, 2 };
    const fp_t out_data_true[] = { -5, -2, 0, 2, 9, 33, 0, 0 };
    const fp_t in_data_transpose[] = { 1, -2, -4, -6, -9, -6, 3, 10 };
    const fp_t out_data_transpose_true[] = { 1, -4, 0, 9, -81, -18 };
    Vector_copy_array(&in_vector, in_data, ncols);
    Vector_copy_array(&in_vector_transpose, in_data_transpose, nrows);
    Vector_copy_array(&out_vector_true, out_data_true, nrows);
    Vector_copy_array(&out_vector_transpose_true, out_data_transpose_true, ncols);

    if (sp_mat.matvec(&sp_mat, &in_vector, &out_vector) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector, &out_vector_true)) return fail_test(__LINE__);
    if (sp_mat.transpose_matvec(&sp_mat, &in_vector_transpose, &out_vector_transpose) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector_transpose, &out_vector_transpose_true)) return fail_test(__LINE__);

    Vector_deinit(&in_vector);
    Vector_deinit(&out_vector);
    Vector_deinit(&out_vector_true);
    Vector_deinit(&out_vector_transpose_true);
    Vector_deinit(&in_vector_transpose);
    Vector_deinit(&out_vector_transpose);
    CSCMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}


TestResult test_coomatrix_interface() {
    printf("test_coomatrix_interface()\n");
    idx_t nrows = 5;
    idx_t ncols = 5;
    idx_t nnz = 10;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    if (sp_mat.nrows(&sp_mat) != nrows) return fail_test(__LINE__);
    if (sp_mat.ncols(&sp_mat) != ncols) return fail_test(__LINE__);
    if (sp_mat.nnz(&sp_mat) != nnz) return fail_test(__LINE__);

    Vector in_vector_good = Vector_empty(ncols);
    Vector out_vector_good = Vector_empty(nrows);
    Vector in_vector_bad = Vector_empty(ncols + 1);
    Vector out_vector_bad = Vector_empty(nrows + 2);

    if (sp_mat.matvec(&sp_mat, &in_vector_good, &out_vector_good) != NO_ERROR)
        return fail_test(__LINE__ - 1);
    if (sp_mat.matvec(&sp_mat, &in_vector_bad, &out_vector_good) != INPUT_VECTOR_DIMENSION_MISMATCH)
        return fail_test(__LINE__ - 1);
    if (sp_mat.matvec(&sp_mat, &in_vector_good, &out_vector_bad) != OUTPUT_VECTOR_DIMENSION_MISMATCH)
        return fail_test(__LINE__ - 1);
    // Here in_ and out_ vectors are swapped since we're dealing with transposes
    if (sp_mat.transpose_matvec(&sp_mat, &out_vector_good, &in_vector_good) != NO_ERROR)
        return fail_test(__LINE__ - 1);
    if (sp_mat.transpose_matvec(&sp_mat, &out_vector_bad, &in_vector_good) != INPUT_VECTOR_DIMENSION_MISMATCH)
        return fail_test(__LINE__ - 1);
    if (sp_mat.transpose_matvec(&sp_mat, &out_vector_good, &in_vector_bad) != OUTPUT_VECTOR_DIMENSION_MISMATCH)
        return fail_test(__LINE__ - 1);

    Vector_deinit(&in_vector_good);
    Vector_deinit(&in_vector_bad);
    Vector_deinit(&out_vector_good);
    Vector_deinit(&out_vector_bad);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coomatrix_meta() {
    printf("test_coomatrix_meta()\n");
    idx_t nrows = 5;
    idx_t ncols = 5;
    idx_t nnz = 10;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);

    if (mat.nrows != nrows) return fail_test(__LINE__);
    if (mat.ncols != ncols) return fail_test(__LINE__);
    if (mat.nonzeros != nnz) return fail_test(__LINE__);

    COOMatrix_free(&mat);

    if (mat.nrows != 0) return fail_test(__LINE__);
    if (mat.ncols != 0) return fail_test(__LINE__);
    if (mat.nonzeros != 0) return fail_test(__LINE__);
    if (mat.row_idx != NULL) return fail_test(__LINE__);
    if (mat.col_idx != NULL) return fail_test(__LINE__);
    if (mat.data != NULL) return fail_test(__LINE__);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_cg_step() {
    printf("test_cg_step()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_step_result_array[] = {  // True value after one iteration
        -0.0864721337641925,
        -0.22028541770108823,
        0.4790074931371193,
        0.8392311963998196,
        0.632732172868417
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_step_result = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&true_step_result, true_step_result_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);

    // Define PCG options
    PCGOptions options = PCG_OPTIONS_DEFAULT;
    options.max_iter = 1;

    // Define solver and obtain solver interface
    PCG cg_solver = PCG_init(options);
    Solver solver_interface = cg_solver.solver(&cg_solver);

    // Run solver for one step
    solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test closeness
    if (!are_close(&guess, &true_step_result)) return fail_test(__LINE__);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_step_result);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_cg() {
    printf("test_cg()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_solution_array[] = {
        0.0767788944723618,
        -0.05988442211055276,
        0.39956783919597993,
        0.5895879396984925,
        0.6521959798994975
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_solution = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);
    Vector_copy_array(&true_solution, true_solution_array, ncols);

    // Define PCG options
    PCGOptions options = PCG_OPTIONS_DEFAULT;

    // Define solver and obtain solver interface
    PCG cg_solver = PCG_init(options);
    Solver solver_interface = cg_solver.solver(&cg_solver);

    // Run solver
    SolverResult result = solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test convergence
    if (!result.converged) return fail_test(__LINE__);
    if (!are_close(&true_solution, &guess)) return fail_test(__LINE__);
    if (result.residual_norm > options.rel_tol * Vector_norm(&guess)) 
        return fail_test(__LINE__ - 1);
    printf(ANSI_COLOR_GREEN "Converged in %zu iterations.\n" ANSI_COLOR_RESET,
        result.iterations);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_solution);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_pcg_step() {
    printf("test_pcg_step()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_step_result_array[] = {  // True value after one iteration
        -0.3721729324977898,
        -0.20446394679249835,
        0.3979485258926394,
        0.9089380348002829,
        0.5894838394902282
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_step_result = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&true_step_result, true_step_result_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);

    JacobiPreconditioner jacobi_precon = JacobiPreconditioner_init(&sp_mat);
    Preconditioner precon_interface = jacobi_precon.preconditioner(&jacobi_precon);
    precon_interface.compute_preconditioner(&precon_interface, &sp_mat);

    // Define PCG options
    PCGOptions options = PCG_OPTIONS_DEFAULT;
    options.max_iter = 1;
    options.preconditioner = &precon_interface;

    // Define solver and obtain solver interface
    PCG pcg_solver = PCG_init(options);
    Solver solver_interface = pcg_solver.solver(&pcg_solver);

    // Run solver for one step
    solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test closeness
    if (!are_close(&guess, &true_step_result)) return fail_test(__LINE__);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_step_result);
    COOMatrix_free(&mat);
    JacobiPreconditioner_free(&jacobi_precon);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_pcg() {
    printf("test_pcg()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_solution_array[] = {
        0.0767788944723618,
        -0.05988442211055276,
        0.39956783919597993,
        0.5895879396984925,
        0.6521959798994975
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_solution = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);
    Vector_copy_array(&true_solution, true_solution_array, ncols);

    JacobiPreconditioner jacobi_precon = JacobiPreconditioner_init(&sp_mat);
    Preconditioner precon_interface = jacobi_precon.preconditioner(&jacobi_precon);
    precon_interface.compute_preconditioner(&precon_interface, &sp_mat);

    // Define PCG options
    PCGOptions options = PCG_OPTIONS_DEFAULT;
    options.preconditioner = &precon_interface;

    // Define solver and obtain solver interface
    PCG pcg_solver = PCG_init(options);
    Solver solver_interface = pcg_solver.solver(&pcg_solver);

    // Run solver
    SolverResult result = solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test convergence
    if (!result.converged) return fail_test(__LINE__);
    if (!are_close(&true_solution, &guess)) return fail_test(__LINE__);
    if (result.residual_norm > options.rel_tol * Vector_norm(&guess)) 
        return fail_test(__LINE__ - 1);
    printf(ANSI_COLOR_GREEN "Converged in %zu iterations.\n" ANSI_COLOR_RESET,
        result.iterations);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_solution);
    COOMatrix_free(&mat);
    JacobiPreconditioner_free(&jacobi_precon);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_bicg_step() {
    printf("test_bicg_step()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_step_result_array[] = {  // True value after one iteration
        -0.0864721337641925,
        -0.22028541770108823,
        0.4790074931371193,
        0.8392311963998196,
        0.632732172868417
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_step_result = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&true_step_result, true_step_result_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);

    // Define BiCG options
    BiCGOptions options = BICG_OPTIONS_DEFAULT;
    options.max_iter = 1;

    // Define solver and obtain solver interface
    BiCG bicg_solver = BiCG_init(options);
    Solver solver_interface = bicg_solver.solver(&bicg_solver);

    // Run solver for one step
    solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test closeness
    if (!are_close(&guess, &true_step_result)) return fail_test(__LINE__);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_step_result);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_bicg() {
    printf("test_bicg()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_solution_array[] = {
        0.0767788944723618,
        -0.05988442211055276,
        0.39956783919597993,
        0.5895879396984925,
        0.6521959798994975
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_solution = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);
    Vector_copy_array(&true_solution, true_solution_array, ncols);

    // Define BiCG options
    BiCGOptions options = BICG_OPTIONS_DEFAULT;

    // Define solver and obtain solver interface
    BiCG bicg_solver = BiCG_init(options);
    Solver solver_interface = bicg_solver.solver(&bicg_solver);

    // Run solver
    SolverResult result = solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test convergence
    if (!result.converged) return fail_test(__LINE__);
    if (!are_close(&true_solution, &guess)) return fail_test(__LINE__);
    if (result.residual_norm > options.rel_tol * Vector_norm(&guess)) 
        return fail_test(__LINE__ - 1);
    printf(ANSI_COLOR_GREEN "Converged in %zu iterations.\n" ANSI_COLOR_RESET,
        result.iterations);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_solution);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_bicgstab_step() {
    printf("test_bicgstab_step()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_step_result_array[] = {  // True value after one iteration
        0.05825371913243593,
        -0.1035325226761542,
        0.43520904384295434,
        0.6368178526192039,
        0.7232321715384776
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_step_result = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&true_step_result, true_step_result_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);

    // Define PBiCGStab options
    PBiCGStabOptions options = PBICGSTAB_OPTIONS_DEFAULT;
    options.max_iter = 1;

    // Define solver and obtain solver interface
    PBiCGStab bicgstab_solver = PBiCGStab_init(options);
    Solver solver_interface = bicgstab_solver.solver(&bicgstab_solver);

    // Run solver for one step
    solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test closeness
    if (!are_close(&guess, &true_step_result)) return fail_test(__LINE__);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_step_result);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_bicgstab() {
    printf("test_bicgstab()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_solution_array[] = {
        0.0767788944723618,
        -0.05988442211055276,
        0.39956783919597993,
        0.5895879396984925,
        0.6521959798994975
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_solution = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);
    Vector_copy_array(&true_solution, true_solution_array, ncols);

    // Define PBiCGStab options
    PBiCGStabOptions options = PBICGSTAB_OPTIONS_DEFAULT;

    // Define solver and obtain solver interface
    PBiCGStab bicgstab_solver = PBiCGStab_init(options);
    Solver solver_interface = bicgstab_solver.solver(&bicgstab_solver);

    // Run solver
    SolverResult result = solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test convergence
    if (!result.converged) return fail_test(__LINE__);
    if (!are_close(&true_solution, &guess)) return fail_test(__LINE__);
    if (result.residual_norm > options.rel_tol * Vector_norm(&guess)) 
        return fail_test(__LINE__ - 1);
    printf(ANSI_COLOR_GREEN "Converged in %zu iterations.\n" ANSI_COLOR_RESET,
        result.iterations);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_solution);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_pbicgstab_step() {
    printf("test_pbicgstab_step()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_step_result_array[] = {  // True value after one iteration
        -0.051919455785542246,
        -0.20873024112460936,
        0.4439310130035785,
        0.6451929013010167,
        0.7203559872247872
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_step_result = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&true_step_result, true_step_result_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);

    JacobiPreconditioner jacobi_precon = JacobiPreconditioner_init(&sp_mat);
    Preconditioner precon_interface = jacobi_precon.preconditioner(&jacobi_precon);
    precon_interface.compute_preconditioner(&precon_interface, &sp_mat);

    // Define PBiCGStab options
    PBiCGStabOptions options = PBICGSTAB_OPTIONS_DEFAULT;
    options.max_iter = 1;
    options.preconditioner = &precon_interface;

    // Define solver and obtain solver interface
    PBiCGStab pbicgstab_solver = PBiCGStab_init(options);
    Solver solver_interface = pbicgstab_solver.solver(&pbicgstab_solver);

    // Run solver for one step
    solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test closeness
    if (!are_close(&guess, &true_step_result)) return fail_test(__LINE__);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_step_result);
    COOMatrix_free(&mat);
    JacobiPreconditioner_free(&jacobi_precon);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_pbicgstab() {
    printf("test_pbicgstab()\n");
    idx_t nrows = 5;
    idx_t ncols = nrows;
    idx_t nnz = 13;

    COOMatrix mat = COOMatrix_init(nrows, ncols, nnz);
    // [ 4  -1   0   0   0 ]
    // [-1   3  -1   0   0 ]
    // [ 0  -1   3  -1   0 ]
    // [ 0   0  -1   3  -1 ]
    // [ 0   0   0  -1   3 ]
    const idx_t mat_rows[] = { 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
    const idx_t mat_cols[] = { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 };
    const fp_t mat_data[] = { 4, -1, -1, 3, -1, -1, 3, -1, -1, 3, -1, -1, 3 };
    COOMatrix_set_row_idx(&mat, mat_rows, nnz);
    COOMatrix_set_col_idx(&mat, mat_cols, nnz);
    COOMatrix_set_data(&mat, mat_data, nnz);
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize vectors
    const fp_t init_guess_array[] = { -1.491, -0.475, 1.784, -0.283, 1.329 }; // Initial guess
    const fp_t rhs_array[] = { 0.367, -0.656, 0.669, 0.717, 1.367 }; // Right hand side
    const fp_t true_solution_array[] = {
        0.0767788944723618,
        -0.05988442211055276,
        0.39956783919597993,
        0.5895879396984925,
        0.6521959798994975
    };
    Vector guess = Vector_empty(nrows);
    Vector rhs = Vector_empty(nrows);
    Vector true_solution = Vector_empty(nrows);
    Vector_copy_array(&guess, init_guess_array, ncols);
    Vector_copy_array(&rhs, rhs_array, nrows);
    Vector_copy_array(&true_solution, true_solution_array, ncols);

    JacobiPreconditioner jacobi_precon = JacobiPreconditioner_init(&sp_mat);
    Preconditioner precon_interface = jacobi_precon.preconditioner(&jacobi_precon);
    precon_interface.compute_preconditioner(&precon_interface, &sp_mat);

    // Define PBiCGStab options
    PBiCGStabOptions options = PBICGSTAB_OPTIONS_DEFAULT;
    options.preconditioner = &precon_interface;

    // Define solver and obtain solver interface
    PBiCGStab pbicgstab_solver = PBiCGStab_init(options);
    Solver solver_interface = pbicgstab_solver.solver(&pbicgstab_solver);

    // Run solver
    SolverResult result = solver_interface.solve(
        &solver_interface,
        &sp_mat,
        &rhs,
        &guess
    );

    // Test convergence
    if (!result.converged) return fail_test(__LINE__);
    if (!are_close(&true_solution, &guess)) return fail_test(__LINE__);
    if (result.residual_norm > options.rel_tol * Vector_norm(&guess)) 
        return fail_test(__LINE__ - 1);
    printf(ANSI_COLOR_GREEN "Converged in %zu iterations.\n" ANSI_COLOR_RESET,
        result.iterations);

    // Free memory
    Vector_deinit(&guess);
    Vector_deinit(&rhs);
    Vector_deinit(&true_solution);
    COOMatrix_free(&mat);
    JacobiPreconditioner_free(&jacobi_precon);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

int main() {
    test_fn tests[] = {
        // test_vector_print,
        test_vector_dot,
        test_vector_norm,
        test_vector_axby,
        test_csrmatrix_get,
        test_cscmatrix_get,
        test_coomatrix_get,
        test_csr_to_coo,
        test_coo_to_csr,
        test_csc_to_coo,
        test_coo_to_csc,
        test_csr_to_csc,
        test_csc_to_csr,
        test_coo_sort_row,
        test_coo_sort_col,
        test_jacobi_preconditioner,
        test_coomatrix_meta,
        test_coomatrix_interface,
        test_coomatrix_matvecs,
        test_csrmatrix_matvecs,
        test_cscmatrix_matvecs,
        test_cg_step,
        test_cg,
        test_pcg_step,
        test_pcg,
        test_bicg_step,
        test_bicg,
        test_bicgstab_step,
        test_bicgstab,
        test_pbicgstab_step,
        test_pbicgstab,
    };

    size_t num_errors = 0;
    size_t num_tests = sizeof(tests) / sizeof(test_fn);

    for (size_t test_i = 0; test_i < num_tests; test_i++) {
        num_errors += tests[test_i]();
    }

    printf(ANSI_COLOR_GREEN "\n%zu passed.\n" ANSI_COLOR_RESET, num_tests - num_errors);
    printf((num_errors) ? ANSI_COLOR_RED "%zu errors.\n" ANSI_COLOR_RESET
                        : ANSI_COLOR_GREEN "%zu errors.\n" ANSI_COLOR_RESET, num_errors);

    return 0;
}
