// test_coomatrix.c: Source file defining unit and ensemble tests for COOMatrix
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
#include <string.h>
#include <stdlib.h>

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
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));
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

TestResult test_coomatrix_compression_ratio() {
    printf("test_coomatrix_compression_ratio()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 24;

    COOMatrix coo_mat = COOMatrix_init(nrows, ncols, nnz);
    SparseMatrix sp_mat = coo_mat.sparse_matrix(&coo_mat);

    if (sp_mat.compression_ratio(&sp_mat) != 72.0 / 150.0) return fail_test(__LINE__);

    COOMatrix_free(&coo_mat);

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
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));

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
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));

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
    COOMatrix_set_row_idx(&mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));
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
    COOMatrix_free(&mat);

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

    Vector_free(&in_vector_good);
    Vector_free(&in_vector_bad);
    Vector_free(&out_vector_good);
    Vector_free(&out_vector_bad);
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

