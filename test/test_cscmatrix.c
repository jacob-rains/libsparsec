// test_cscmatrix.c: Source file defining unit and ensemble tests for CSCMatrix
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
    CSCMatrix_set_row_idx(&csc_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSCMatrix_set_data(&csc_mat, mat_data, ARRAY_SIZE(mat_data));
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

TestResult test_cscmatrix_compression_ratio() {
    printf("test_cscmatrix_compression_ratio()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 24;

    CSCMatrix csc_mat = CSCMatrix_init(nrows, ncols, nnz);
    SparseMatrix sp_mat = csc_mat.sparse_matrix(&csc_mat);

    if (sp_mat.compression_ratio(&sp_mat) != 59.0 / 150.0) return fail_test(__LINE__);

    CSCMatrix_free(&csc_mat);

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
    CSCMatrix_set_row_idx(&mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSCMatrix_set_col_ptrs(&mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSCMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));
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
    CSCMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

