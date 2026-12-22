// test_csrmatrix.c: Source file defining unit and ensemble tests for CSRMatrix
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
    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&csr_mat, mat_data, ARRAY_SIZE(mat_data));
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

TestResult test_csrmatrix_compression_ratio() {
    printf("test_csrmatrix_compression_ratio()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 24;

    CSRMatrix csr_mat = CSRMatrix_init(nrows, ncols, nnz);
    SparseMatrix sp_mat = csr_mat.sparse_matrix(&csr_mat);

    if (sp_mat.compression_ratio(&sp_mat) != 64.0 / 150.0) return fail_test(__LINE__);

    CSRMatrix_free(&csr_mat);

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
    CSRMatrix_set_row_ptrs(&mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));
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
    CSRMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

