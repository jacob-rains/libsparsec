// test_diagmatrix.c: Source file defining unit and ensemble tests for DIAGMatrix
// objects.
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

TestResult test_diagmatrix_get() {
    printf("test_diagmatrix_get()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    // idx_t nnz = 44;
    idx_t ndiags = 17;

    DIAGMatrix diag_mat = DIAGMatrix_init(nrows, ncols, ndiags);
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
    const sidx_t mat_offset[] = { -12, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7 };
    const fp_t mat_data[] = {
        -32,  0,  0,  0,  0,  0,  0,  0,  0,  0,
         78,  0,  0,  0,-21,  0,  0,  0,  0,  0,
        -66,-38,  0,  0,  0, 95,  0,  0,  0,  0,
        -63,  0,  0,  0,-97, 36,  0,  0,  0,  0,
          0,  9,  0,  0,  0,-70, 72,  0,  0,  0,
          0,  0,  0,  0,  5, 19, 40, 52,  0,  0,
          0, 97,  0,  0,-18,  0, 80,  9,  0,  0,
          0,  0, 13,  0,  0,  3, 21, 92,  0,  0,
          0,  0,  0,  0,  0, 33,  0,  0,  0,  0,
         71,  0,-97,  0,  0,  0,  0,-45,  0,  0,
          0, 58,  0,  0, 56,  0, 77,  0,  0,  0,
          0,  0,  0,-81,  0,  0,  0,  0,  0,  0,
          0,  0,-63,  0,-13,  0,  0,  0,  0,  0,
          0, 18,-66, 93,  0,  0,  0,  0,  0,  0,
         52, 86,  0, 15,  0,  0,  0,  0,  0,  0,
         43, 20, 95,  0,  0,  0,  0,  0,  0,  0,
        -77,  0,  0,  0,  0,  0,  0,  0,  0,  0
    };
    DIAGMatrix_set_offset(&diag_mat, mat_offset, ARRAY_SIZE(mat_offset));
    DIAGMatrix_set_data(&diag_mat, mat_data, ARRAY_SIZE(mat_data));
    SparseMatrix sp_mat = diag_mat.sparse_matrix(&diag_mat);

    if (sp_mat.get(&sp_mat, 0, 1) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 4) != 52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 5) != 43) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 0, 7) != -77) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 0) != 71) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 1) != 58) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 4) != 18) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 5) != 86) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 6) != 20) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 1, 8) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 4) != -63) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 5) != -66) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 2, 7) != 95) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 2) != -97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 4) != -81) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 6) != 93) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 3, 7) != 15) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 0) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 4) != 56) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 4, 6) != -13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 1) != 97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 5, 2) != 13) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 6, 6) != 77) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 0) != -63) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 1) != 9) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 7, 5) != 33) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 0) != -66) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 4) != -18) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 5) != 3) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 8, 7) != -45) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 0) != 78) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 1) != -38) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 4) != 5) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 9, 6) != 21) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 5) != 19) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 6) != 80) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 10, 7) != 92) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 1) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 2) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 3) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 4) != -97) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 5) != -70) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 6) != 40) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 11, 7) != 9) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 0) != -32) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 1) != 0) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 5) != 36) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 6) != 72) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 12, 7) != 52) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 13, 4) != -21) return fail_test(__LINE__);
    if (sp_mat.get(&sp_mat, 13, 5) != 95) return fail_test(__LINE__);

    DIAGMatrix_free(&diag_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_diagmatrix_compression_ratio() {
    printf("test_diagmatrix_compression_ratio()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t ndiags = 17;

    DIAGMatrix diag_mat = DIAGMatrix_init(nrows, ncols, ndiags);
    SparseMatrix sp_mat = diag_mat.sparse_matrix(&diag_mat);

    if (sp_mat.compression_ratio(&sp_mat) != 187.0 / 150.0) return fail_test(__LINE__);

    DIAGMatrix_free(&diag_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_diagmatrix_matvecs() {
    printf("test_diagmatrix_matvecs()\n");
    idx_t nrows = 8;
    idx_t ncols = 6;
    // idx_t nnz = 7;
    idx_t ndiags = 3;

    DIAGMatrix mat = DIAGMatrix_init(nrows, ncols, ndiags);
    // [1   |  3     ]
    // [  2 |        ]
    // [----+--------] // Intentional blank line
    // [    | -1     ]
    // [    |    3   ]
    // [    |    9  3]
    // [----+--------] // Intentional blank bottom lines
    // [----+--------]
    //      ^ Intentional blank column
    const sidx_t mat_offset[] = { -1, 0, 3 };
    const fp_t mat_data[] = {
        0, 0, 0, 0, 9, 0,
        1, 2, 0, -1, 3, 3,
        3, 0, 0, 0, 0, 0
    };
    DIAGMatrix_set_offset(&mat, mat_offset, ARRAY_SIZE(mat_offset));
    DIAGMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));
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
    Vector_copy_array(&in_vector, in_data, ARRAY_SIZE(in_data));
    Vector_copy_array(&in_vector_transpose, in_data_transpose, ARRAY_SIZE(in_data_transpose));
    Vector_copy_array(&out_vector_true, out_data_true, ARRAY_SIZE(out_data_true));
    Vector_copy_array(&out_vector_transpose_true, out_data_transpose_true, ARRAY_SIZE(out_data_transpose_true));

    if (sp_mat.matvec(&sp_mat, &in_vector, &out_vector) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector, &out_vector_true)) return fail_test(__LINE__);
    if (sp_mat.transpose_matvec(&sp_mat, &in_vector_transpose, &out_vector_transpose) != NO_ERROR) return fail_test(__LINE__);
    if (!are_close(&out_vector_transpose, &out_vector_transpose_true)) return fail_test(__LINE__);

    Vector_free(&in_vector);
    Vector_free(&out_vector);
    Vector_free(&out_vector_true);
    Vector_free(&out_vector_transpose_true);
    Vector_free(&in_vector_transpose);
    Vector_free(&out_vector_transpose);
    DIAGMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

