// test_convert.c: Source file defining unit and ensemble tests for SparseMatrix
// implementation conversions.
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
#include "sparsec_sparsematrix.h"

#include "test_common.h"
#include <stdbool.h>
#include <string.h>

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
    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&csr_mat, mat_data, ARRAY_SIZE(mat_data));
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
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));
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
    CSCMatrix_set_row_idx(&csc_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSCMatrix_set_data(&csc_mat, mat_data, ARRAY_SIZE(mat_data));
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
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));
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
    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&csr_mat, mat_data, ARRAY_SIZE(mat_data));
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
    CSCMatrix_set_row_idx(&csc_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSCMatrix_set_data(&csc_mat, mat_data, ARRAY_SIZE(mat_data));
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

TestResult test_diag_to_coo() {
    printf("test_diag_to_coo()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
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
    COOMatrix coo_mat = DIAG_to_COO(&diag_mat);
    DIAGMatrix_free(&diag_mat);
    const idx_t nnz = coo_mat.nonzeros;
    COOMatrix_sort_by_row(&coo_mat);

    const idx_t true_coo_rows[] = {
        0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 5, 5, 6, 7, 7,
        7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10,
        10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13
    };
    const idx_t true_coo_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 
    };
    const fp_t true_coo_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95 
    };

    if (memcmp(coo_mat.row_idx, true_coo_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.col_idx, true_coo_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.data, true_coo_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coo_to_diag() {
    printf("test_coo_to_diag()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;
    idx_t ndiags = 17;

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
        0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 5, 5, 6, 7, 7,
        7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10,
        10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13
    };
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 
    };
    const fp_t mat_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95 
    };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));


    DIAGMatrix diag_mat = COO_to_DIAG(&coo_mat);
    COOMatrix_free(&coo_mat);
    const sidx_t true_diag_offset[] = { -12, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7 };
    const fp_t true_diag_data[] = {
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

    SparseMatrix sp_mat = diag_mat.sparse_matrix(&diag_mat);
    if (sp_mat.nnz(&sp_mat) != nnz) return fail_test(__LINE__);
    if (diag_mat.ndiags != ndiags) return fail_test(__LINE__);
    if (memcmp(diag_mat.offset, true_diag_offset, ARRAY_SIZE(true_diag_offset) * sizeof(sidx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(diag_mat.data, true_diag_data, ARRAY_SIZE(true_diag_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    DIAGMatrix_free(&diag_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_diag_to_csr() {
    printf("test_diag_to_csr()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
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
    CSRMatrix csr_mat = DIAG_to_CSR(&diag_mat);
    DIAGMatrix_free(&diag_mat);

    const idx_t true_csr_rows[] = {
        0, 3, 8, 11, 15,
        17, 19, 20, 23, 27,
        31, 34, 38, 42, 44, 44
    };
    const idx_t true_csr_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5
    };
    const fp_t true_csr_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95
    };

    if (memcmp(csr_mat.row_ptrs, true_csr_rows, ARRAY_SIZE(true_csr_rows) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.col_idx, true_csr_cols, ARRAY_SIZE(true_csr_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.data, true_csr_data, ARRAY_SIZE(true_csr_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSRMatrix_free(&csr_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_diag_to_csc() {
    printf("test_diag_to_csc()\n");
    idx_t nrows = 10;
    idx_t ncols = 15;
    idx_t ndiags = 19;
    // idx_t nnz = 52;

    DIAGMatrix diag_mat = DIAGMatrix_init(nrows, ncols, ndiags);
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
    const sidx_t mat_offset[] = { -8, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12 };
    const fp_t mat_data[] = {
          4,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0, -59,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,  93,   0,   0,   0,   0,   0,   0,   0,
          0,   0,  78,   0,   0,   0,   0,   0,   0,   0,
          0, -74,  38,   0,   0, -96,   0,   0,   0,   0,
        -11,   0,   0,   0,  93,   0, -67,   0,   0,   0,
          0,  15, -81,   0,  25,   0, -87, -47,   0,   0,
         76,   0, -54,   0,   0,   0, -35, -47,  42,   0,
          0, -13,   0,  62,  72, -40, -95, -53, -57,   0,
          0,   0,   0,  54,   0, -85,  30,   0,   0,   0,
          0,   0,  49,   0,   0,   0,   0, -88, -32,   0,
         61,  88,   0,   0,   0,  98,   0,   0,   0,   0,
        -62,   0,  -3, -37,   0,   0,   0,   0,   0,   0,
          0,   0,   0,  23,  -6, -46,   0,   0,   0,   0,
          0,  79,   0,   0, -56, -21,   0,   0,   0,   0,
          0,  34,   0,   0,   0,   0,   0,   0,   0,   0,
          0, -82,   0,  45,   0,   0,   0,   0,   0,   0,
         98,  78, -52,   0,   0,   0,   0,   0,   0,   0,
         18,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    };
    DIAGMatrix_set_offset(&diag_mat, mat_offset, ARRAY_SIZE(mat_offset));
    DIAGMatrix_set_data(&diag_mat, mat_data, ARRAY_SIZE(mat_data));
    CSCMatrix csc_mat = DIAG_to_CSC(&diag_mat);
    DIAGMatrix_free(&diag_mat);

    const idx_t true_csc_rows[] = {
        0, 2, 8, 2, 4, 8, 1, 2, 3, 5, 6, 7, 0,
        3, 5, 6, 0, 1, 2, 3, 4, 8, 5, 6, 7, 8,
        2, 5, 6, 7, 8, 1, 3, 6, 7, 8, 1, 3, 5,
        8, 0, 1, 4, 7, 1, 4, 5, 8, 0, 2, 3, 5
    };
    const idx_t true_csc_cols[] = { 0, 3, 6, 12, 12, 16, 22, 26, 31, 36, 40, 44, 48, 52, 52, 52};
    const fp_t true_csc_data[] = {
        76, -11, 4, 15, -74, -59, -13, -54, -81, 38, 78, 93, 61,
        62, 25, 93, -62, 88, 49, 54, 72, -96, -40, -35, -87, -67,
        -3, -85, -95, -47, -47, 79, -37, 30, -53, 42, 34, 23, 98,
        -57, 98, -82, -6, -88, 78, -56, -46, -32, 18, -52, 45, -21
    };

    if (memcmp(csc_mat.row_idx, true_csc_rows, ARRAY_SIZE(true_csc_rows) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.col_ptrs, true_csc_cols, ARRAY_SIZE(true_csc_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.data, true_csc_data, ARRAY_SIZE(true_csc_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSCMatrix_free(&csc_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csr_to_diag() {
    printf("test_csr_to_diag()\n");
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
    const idx_t mat_rows[] = {
        0, 3, 8, 11, 15,
        17, 19, 20, 23, 27,
        31, 34, 38, 42, 44, 44
    };
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5
    };
    const fp_t mat_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95
    };

    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&csr_mat, mat_data, ARRAY_SIZE(mat_data));
    DIAGMatrix diag_mat = CSR_to_DIAG(&csr_mat);
    CSRMatrix_free(&csr_mat);

    const sidx_t true_diag_offset[] = { -12, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7 };
    const fp_t true_diag_data[] = {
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
    if (memcmp(diag_mat.offset, true_diag_offset, ARRAY_SIZE(true_diag_offset) * sizeof(sidx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(diag_mat.data, true_diag_data, ARRAY_SIZE(true_diag_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    DIAGMatrix_free(&diag_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csc_to_diag() {
    printf("test_csc_to_diag()\n");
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
    const idx_t mat_rows[] = {
        0, 2, 8, 2, 4, 8, 1, 2, 3, 5, 6, 7, 0,
        3, 5, 6, 0, 1, 2, 3, 4, 8, 5, 6, 7, 8,
        2, 5, 6, 7, 8, 1, 3, 6, 7, 8, 1, 3, 5,
        8, 0, 1, 4, 7, 1, 4, 5, 8, 0, 2, 3, 5
    };
    const idx_t mat_cols[] = {
        0, 3, 6, 12, 12, 16, 22, 26, 31, 36, 40, 44, 48, 52, 52, 52
    };
    const fp_t mat_data[] = {
        76, -11, 4, 15, -74, -59, -13, -54, -81, 38, 78, 93, 61,
        62, 25, 93, -62, 88, 49, 54, 72, -96, -40, -35, -87, -67,
        -3, -85, -95, -47, -47, 79, -37, 30, -53, 42, 34, 23, 98,
        -57, 98, -82, -6, -88, 78, -56, -46, -32, 18, -52, 45, -21
    };

    CSCMatrix_set_row_idx(&csc_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSCMatrix_set_data(&csc_mat, mat_data, ARRAY_SIZE(mat_data));
    DIAGMatrix diag_mat = CSC_to_DIAG(&csc_mat);
    CSCMatrix_free(&csc_mat);

    const sidx_t true_diag_offset[] = { -8, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12 };
    const fp_t true_diag_data[] = {
          4,   0,   0,   0,   0,   0,   0,   0,   0,   0,
          0, -59,   0,   0,   0,   0,   0,   0,   0,   0,
          0,   0,  93,   0,   0,   0,   0,   0,   0,   0,
          0,   0,  78,   0,   0,   0,   0,   0,   0,   0,
          0, -74,  38,   0,   0, -96,   0,   0,   0,   0,
        -11,   0,   0,   0,  93,   0, -67,   0,   0,   0,
          0,  15, -81,   0,  25,   0, -87, -47,   0,   0,
         76,   0, -54,   0,   0,   0, -35, -47,  42,   0,
          0, -13,   0,  62,  72, -40, -95, -53, -57,   0,
          0,   0,   0,  54,   0, -85,  30,   0,   0,   0,
          0,   0,  49,   0,   0,   0,   0, -88, -32,   0,
         61,  88,   0,   0,   0,  98,   0,   0,   0,   0,
        -62,   0,  -3, -37,   0,   0,   0,   0,   0,   0,
          0,   0,   0,  23,  -6, -46,   0,   0,   0,   0,
          0,  79,   0,   0, -56, -21,   0,   0,   0,   0,
          0,  34,   0,   0,   0,   0,   0,   0,   0,   0,
          0, -82,   0,  45,   0,   0,   0,   0,   0,   0,
         98,  78, -52,   0,   0,   0,   0,   0,   0,   0,
         18,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    };
    if (memcmp(diag_mat.offset, true_diag_offset, ARRAY_SIZE(true_diag_offset) * sizeof(sidx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(diag_mat.data, true_diag_data, ARRAY_SIZE(true_diag_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    DIAGMatrix_free(&diag_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_ei_to_coo() {
    printf("test_ei_to_coo()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t width = 5;

    EIMatrix ei_mat = EIMatrix_init(nrows, ncols, width);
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
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 0,
        0, 1, 4, 5, 6,
        4, 5, 7, 0, 0,
        2, 4, 6, 7, 0,
        4, 6, 0, 0, 0,
        1, 2, 0, 0, 0,
        6, 0, 0, 0, 0,
        0, 1, 5, 0, 0,
        0, 4, 5, 7, 0,
        0, 1, 4, 6, 0,
        5, 6, 7, 0, 0,
        4, 5, 6, 7, 0,
        0, 5, 6, 7, 0,
        4, 5, 0, 0, 0,
        0, 0, 0, 0, 0
    };
    const fp_t mat_data[] = {
         52,  43, -77,   0,   0,
         71,  58,  18,  86,  20,
        -63, -66,  95,   0,   0,
        -97, -81,  93,  15,   0,
         56, -13,   0,   0,   0,
         97,  13,   0,   0,   0,
         77,   0,   0,   0,   0,
        -63,   9,  33,   0,   0,
        -66, -18,   3, -45,   0,
         78, -38,   5,  21,   0,
         19,  80,  92,   0,   0,
        -97, -70,  40,   9,   0,
        -32,  36,  72,  52,   0,
        -21,  95,   0,   0,   0,
          0,   0,   0,   0,   0
    };
    EIMatrix_set_col_idx(&ei_mat, mat_cols, ARRAY_SIZE(mat_cols));
    EIMatrix_set_data(&ei_mat, mat_data, ARRAY_SIZE(mat_data));
    COOMatrix coo_mat = EI_to_COO(&ei_mat);
    EIMatrix_free(&ei_mat);
    const idx_t nnz = coo_mat.nonzeros;
    COOMatrix_sort_by_row(&coo_mat);

    const idx_t true_coo_rows[] = {
        0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 5, 5, 6, 7, 7,
        7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10,
        10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13
    };
    const idx_t true_coo_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 
    };
    const fp_t true_coo_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95 
    };

    if (memcmp(coo_mat.row_idx, true_coo_rows, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.col_idx, true_coo_cols, nnz * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(coo_mat.data, true_coo_data, nnz * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    COOMatrix_free(&coo_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_coo_to_ei() {
    printf("test_coo_to_ei()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;
    idx_t width = 5;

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
        0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 5, 5, 6, 7, 7,
        7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10,
        10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13
    };
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5 
    };
    const fp_t mat_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95
    };
    COOMatrix_set_row_idx(&coo_mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&coo_mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&coo_mat, mat_data, ARRAY_SIZE(mat_data));

    EIMatrix ei_mat = COO_to_EI(&coo_mat);
    COOMatrix_free(&coo_mat);
    const idx_t true_ei_cols[] = {
        4, 5, 7, 0, 0,
        0, 1, 4, 5, 6,
        4, 5, 7, 0, 0,
        2, 4, 6, 7, 0,
        4, 6, 0, 0, 0,
        1, 2, 0, 0, 0,
        6, 0, 0, 0, 0,
        0, 1, 5, 0, 0,
        0, 4, 5, 7, 0,
        0, 1, 4, 6, 0,
        5, 6, 7, 0, 0,
        4, 5, 6, 7, 0,
        0, 5, 6, 7, 0,
        4, 5, 0, 0, 0,
        0, 0, 0, 0, 0
    };
    const fp_t true_ei_data[] = {
         52,  43, -77,   0,   0,
         71,  58,  18,  86,  20,
        -63, -66,  95,   0,   0,
        -97, -81,  93,  15,   0,
         56, -13,   0,   0,   0,
         97,  13,   0,   0,   0,
         77,   0,   0,   0,   0,
        -63,   9,  33,   0,   0,
        -66, -18,   3, -45,   0,
         78, -38,   5,  21,   0,
         19,  80,  92,   0,   0,
        -97, -70,  40,   9,   0,
        -32,  36,  72,  52,   0,
        -21,  95,   0,   0,   0,
          0,   0,   0,   0,   0
    };

    SparseMatrix sp_mat = ei_mat.sparse_matrix(&ei_mat);
    if (sp_mat.nnz(&sp_mat) != nnz) return fail_test(__LINE__);
    if (ei_mat.width != width) return fail_test(__LINE__);
    if (memcmp(ei_mat.col_idx, true_ei_cols, ARRAY_SIZE(true_ei_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(ei_mat.data, true_ei_data, ARRAY_SIZE(true_ei_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    EIMatrix_free(&ei_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_ei_to_csr() {
    printf("test_ei_to_csr()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t width = 5;

    EIMatrix ei_mat = EIMatrix_init(nrows, ncols, width);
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
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 0,
        0, 1, 4, 5, 6,
        4, 5, 7, 0, 0,
        2, 4, 6, 7, 0,
        4, 6, 0, 0, 0,
        1, 2, 0, 0, 0,
        6, 0, 0, 0, 0,
        0, 1, 5, 0, 0,
        0, 4, 5, 7, 0,
        0, 1, 4, 6, 0,
        5, 6, 7, 0, 0,
        4, 5, 6, 7, 0,
        0, 5, 6, 7, 0,
        4, 5, 0, 0, 0,
        0, 0, 0, 0, 0
    };
    const fp_t mat_data[] = {
         52,  43, -77,   0,   0,
         71,  58,  18,  86,  20,
        -63, -66,  95,   0,   0,
        -97, -81,  93,  15,   0,
         56, -13,   0,   0,   0,
         97,  13,   0,   0,   0,
         77,   0,   0,   0,   0,
        -63,   9,  33,   0,   0,
        -66, -18,   3, -45,   0,
         78, -38,   5,  21,   0,
         19,  80,  92,   0,   0,
        -97, -70,  40,   9,   0,
        -32,  36,  72,  52,   0,
        -21,  95,   0,   0,   0,
          0,   0,   0,   0,   0
    };
    EIMatrix_set_col_idx(&ei_mat, mat_cols, ARRAY_SIZE(mat_cols));
    EIMatrix_set_data(&ei_mat, mat_data, ARRAY_SIZE(mat_data));
    CSRMatrix csr_mat = EI_to_CSR(&ei_mat);
    EIMatrix_free(&ei_mat);

    const idx_t true_csr_rows[] = {
        0, 3, 8, 11, 15,
        17, 19, 20, 23, 27,
        31, 34, 38, 42, 44, 44
    };
    const idx_t true_csr_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5
    };
    const fp_t true_csr_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95
    };

    if (memcmp(csr_mat.row_ptrs, true_csr_rows, ARRAY_SIZE(true_csr_rows) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.col_idx, true_csr_cols, ARRAY_SIZE(true_csr_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csr_mat.data, true_csr_data, ARRAY_SIZE(true_csr_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSRMatrix_free(&csr_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_ei_to_csc() {
    printf("test_ei_to_csc()\n");
    idx_t nrows = 10;
    idx_t ncols = 15;
    idx_t width = 8;

    EIMatrix ei_mat = EIMatrix_init(nrows, ncols, width);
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
    const idx_t mat_cols[] = {
        0,  4,  5, 10, 12,  0,  0,  0,
        2,  5,  8,  9, 10, 11,  0,  0,
        0,  1,  2,  5,  7, 12,  0,  0,
        2,  4,  5,  8,  9, 12,  0,  0,
        1,  5, 10, 11,  0,  0,  0,  0,
        2,  4,  6,  7,  9, 11, 12,  0,
        2,  4,  6,  7,  8,  0,  0,  0,
        2,  6,  7,  8, 10,  0,  0,  0,
        0,  1,  5,  6,  7,  8,  9, 11,
        0,  0,  0,  0,  0,  0,  0,  0
    };
    const fp_t mat_data[] = {
         76,  61, -62,  98,  18,   0,   0,   0,
        -13,  88,  79,  34, -82,  78,   0,   0,
        -11,  15, -54,  49,  -3, -52,   0,   0,
        -81,  62,  54, -37,  23,  45,   0,   0,
        -74,  72,  -6, -56,   0,   0,   0,   0,
         38,  25, -40, -85,  98, -46, -21,   0,
         78,  93, -35, -95,  30,   0,   0,   0,
         93, -87, -47, -53, -88,   0,   0,   0,
          4, -59, -96, -67, -47,  42, -57, -32,
          0,   0,   0,   0,   0,   0,   0,   0
    };
    EIMatrix_set_col_idx(&ei_mat, mat_cols, ARRAY_SIZE(mat_cols));
    EIMatrix_set_data(&ei_mat, mat_data, ARRAY_SIZE(mat_data));
    CSCMatrix csc_mat = EI_to_CSC(&ei_mat);
    EIMatrix_free(&ei_mat);

    const idx_t true_csc_rows[] = {
        0, 2, 8, 2, 4, 8, 1, 2, 3, 5, 6, 7, 0,
        3, 5, 6, 0, 1, 2, 3, 4, 8, 5, 6, 7, 8,
        2, 5, 6, 7, 8, 1, 3, 6, 7, 8, 1, 3, 5,
        8, 0, 1, 4, 7, 1, 4, 5, 8, 0, 2, 3, 5
    };
    const idx_t true_csc_cols[] = { 0, 3, 6, 12, 12, 16, 22, 26, 31, 36, 40, 44, 48, 52, 52, 52};
    const fp_t true_csc_data[] = {
        76, -11, 4, 15, -74, -59, -13, -54, -81, 38, 78, 93, 61,
        62, 25, 93, -62, 88, 49, 54, 72, -96, -40, -35, -87, -67,
        -3, -85, -95, -47, -47, 79, -37, 30, -53, 42, 34, 23, 98,
        -57, 98, -82, -6, -88, 78, -56, -46, -32, 18, -52, 45, -21
    };

    if (memcmp(csc_mat.row_idx, true_csc_rows, ARRAY_SIZE(true_csc_rows) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.col_ptrs, true_csc_cols, ARRAY_SIZE(true_csc_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(csc_mat.data, true_csc_data, ARRAY_SIZE(true_csc_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    CSCMatrix_free(&csc_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csr_to_ei() {
    printf("test_csr_to_ei()\n");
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
    const idx_t mat_rows[] = {
        0, 3, 8, 11, 15,
        17, 19, 20, 23, 27,
        31, 34, 38, 42, 44, 44
    };
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 1, 4, 5, 6, 4, 5, 7,
        2, 4, 6, 7, 4, 6, 1, 2, 6, 0, 1,
        5, 0, 4, 5, 7, 0, 1, 4, 6, 5, 6,
        7, 4, 5, 6, 7, 0, 5, 6, 7, 4, 5
    };
    const fp_t mat_data[] = {
        52, 43, -77, 71, 58, 18, 86, 20, -63, -66, 95,
        -97, -81, 93, 15, 56, -13, 97, 13, 77, -63, 9,
        33, -66, -18, 3, -45, 78, -38, 5, 21, 19, 80,
        92, -97, -70, 40, 9, -32, 36, 72, 52, -21, 95
    };

    CSRMatrix_set_row_ptrs(&csr_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&csr_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&csr_mat, mat_data, ARRAY_SIZE(mat_data));
    EIMatrix ei_mat = CSR_to_EI(&csr_mat);
    CSRMatrix_free(&csr_mat);

    const idx_t true_ei_cols[] = {
        4, 5, 7, 0, 0,
        0, 1, 4, 5, 6,
        4, 5, 7, 0, 0,
        2, 4, 6, 7, 0,
        4, 6, 0, 0, 0,
        1, 2, 0, 0, 0,
        6, 0, 0, 0, 0,
        0, 1, 5, 0, 0,
        0, 4, 5, 7, 0,
        0, 1, 4, 6, 0,
        5, 6, 7, 0, 0,
        4, 5, 6, 7, 0,
        0, 5, 6, 7, 0,
        4, 5, 0, 0, 0,
        0, 0, 0, 0, 0
    };
    const fp_t true_ei_data[] = {
         52,  43, -77,   0,   0,
         71,  58,  18,  86,  20,
        -63, -66,  95,   0,   0,
        -97, -81,  93,  15,   0,
         56, -13,   0,   0,   0,
         97,  13,   0,   0,   0,
         77,   0,   0,   0,   0,
        -63,   9,  33,   0,   0,
        -66, -18,   3, -45,   0,
         78, -38,   5,  21,   0,
         19,  80,  92,   0,   0,
        -97, -70,  40,   9,   0,
        -32,  36,  72,  52,   0,
        -21,  95,   0,   0,   0,
          0,   0,   0,   0,   0
    };

    if (memcmp(ei_mat.col_idx, true_ei_cols, ARRAY_SIZE(true_ei_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(ei_mat.data, true_ei_data, ARRAY_SIZE(true_ei_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    EIMatrix_free(&ei_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_csc_to_ei() {
    printf("test_csc_to_ei()\n");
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
    const idx_t mat_rows[] = {
        0, 2, 8, 2, 4, 8, 1, 2, 3, 5, 6, 7, 0,
        3, 5, 6, 0, 1, 2, 3, 4, 8, 5, 6, 7, 8,
        2, 5, 6, 7, 8, 1, 3, 6, 7, 8, 1, 3, 5,
        8, 0, 1, 4, 7, 1, 4, 5, 8, 0, 2, 3, 5
    };
    const idx_t mat_cols[] = {
        0, 3, 6, 12, 12, 16, 22, 26, 31, 36, 40, 44, 48, 52, 52, 52
    };
    const fp_t mat_data[] = {
        76, -11, 4, 15, -74, -59, -13, -54, -81, 38, 78, 93, 61,
        62, 25, 93, -62, 88, 49, 54, 72, -96, -40, -35, -87, -67,
        -3, -85, -95, -47, -47, 79, -37, 30, -53, 42, 34, 23, 98,
        -57, 98, -82, -6, -88, 78, -56, -46, -32, 18, -52, 45, -21
    };

    CSCMatrix_set_row_idx(&csc_mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSCMatrix_set_col_ptrs(&csc_mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSCMatrix_set_data(&csc_mat, mat_data, ARRAY_SIZE(mat_data));
    EIMatrix ei_mat = CSC_to_EI(&csc_mat);
    CSCMatrix_free(&csc_mat);

    const idx_t true_ei_cols[] = {
        0,  4,  5, 10, 12,  0,  0,  0,
        2,  5,  8,  9, 10, 11,  0,  0,
        0,  1,  2,  5,  7, 12,  0,  0,
        2,  4,  5,  8,  9, 12,  0,  0,
        1,  5, 10, 11,  0,  0,  0,  0,
        2,  4,  6,  7,  9, 11, 12,  0,
        2,  4,  6,  7,  8,  0,  0,  0,
        2,  6,  7,  8, 10,  0,  0,  0,
        0,  1,  5,  6,  7,  8,  9, 11,
        0,  0,  0,  0,  0,  0,  0,  0
    };
    const fp_t true_ei_data[] = {
         76,  61, -62,  98,  18,   0,   0,   0,
        -13,  88,  79,  34, -82,  78,   0,   0,
        -11,  15, -54,  49,  -3, -52,   0,   0,
        -81,  62,  54, -37,  23,  45,   0,   0,
        -74,  72,  -6, -56,   0,   0,   0,   0,
         38,  25, -40, -85,  98, -46, -21,   0,
         78,  93, -35, -95,  30,   0,   0,   0,
         93, -87, -47, -53, -88,   0,   0,   0,
          4, -59, -96, -67, -47,  42, -57, -32,
          0,   0,   0,   0,   0,   0,   0,   0
    };

    if (memcmp(ei_mat.col_idx, true_ei_cols, ARRAY_SIZE(true_ei_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(ei_mat.data, true_ei_data, ARRAY_SIZE(true_ei_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    EIMatrix_free(&ei_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_diag_to_ei() {
    printf("test_diag_to_ei()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t ndiags = 17;
    idx_t nnz = 44;
    idx_t width = 5;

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

    EIMatrix ei_mat = DIAG_to_EI(&diag_mat);
    DIAGMatrix_free(&diag_mat);
    const idx_t true_ei_cols[] = {
        4, 5, 7, 0, 0,
        0, 1, 4, 5, 6,
        4, 5, 7, 0, 0,
        2, 4, 6, 7, 0,
        4, 6, 0, 0, 0,
        1, 2, 0, 0, 0,
        6, 0, 0, 0, 0,
        0, 1, 5, 0, 0,
        0, 4, 5, 7, 0,
        0, 1, 4, 6, 0,
        5, 6, 7, 0, 0,
        4, 5, 6, 7, 0,
        0, 5, 6, 7, 0,
        4, 5, 0, 0, 0,
        0, 0, 0, 0, 0
    };
    const fp_t true_ei_data[] = {
         52,  43, -77,   0,   0,
         71,  58,  18,  86,  20,
        -63, -66,  95,   0,   0,
        -97, -81,  93,  15,   0,
         56, -13,   0,   0,   0,
         97,  13,   0,   0,   0,
         77,   0,   0,   0,   0,
        -63,   9,  33,   0,   0,
        -66, -18,   3, -45,   0,
         78, -38,   5,  21,   0,
         19,  80,  92,   0,   0,
        -97, -70,  40,   9,   0,
        -32,  36,  72,  52,   0,
        -21,  95,   0,   0,   0,
          0,   0,   0,   0,   0
    };

    SparseMatrix sp_mat = ei_mat.sparse_matrix(&ei_mat);
    if (sp_mat.nnz(&sp_mat) != nnz) return fail_test(__LINE__);
    if (ei_mat.width != width) return fail_test(__LINE__);
    if (memcmp(ei_mat.col_idx, true_ei_cols, ARRAY_SIZE(true_ei_cols) * sizeof(idx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(ei_mat.data, true_ei_data, ARRAY_SIZE(true_ei_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    EIMatrix_free(&ei_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

TestResult test_ei_to_diag() {
    printf("test_ei_to_diag()\n");
    idx_t nrows = 15;
    idx_t ncols = 10;
    idx_t nnz = 44;
    idx_t width = 5;
    idx_t ndiags = 17;

    EIMatrix ei_mat = EIMatrix_init(nrows, ncols, width);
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
    const idx_t mat_cols[] = {
        4, 5, 7, 0, 0,
        0, 1, 4, 5, 6,
        4, 5, 7, 0, 0,
        2, 4, 6, 7, 0,
        4, 6, 0, 0, 0,
        1, 2, 0, 0, 0,
        6, 0, 0, 0, 0,
        0, 1, 5, 0, 0,
        0, 4, 5, 7, 0,
        0, 1, 4, 6, 0,
        5, 6, 7, 0, 0,
        4, 5, 6, 7, 0,
        0, 5, 6, 7, 0,
        4, 5, 0, 0, 0,
        0, 0, 0, 0, 0
    };
    const fp_t mat_data[] = {
         52,  43, -77,   0,   0,
         71,  58,  18,  86,  20,
        -63, -66,  95,   0,   0,
        -97, -81,  93,  15,   0,
         56, -13,   0,   0,   0,
         97,  13,   0,   0,   0,
         77,   0,   0,   0,   0,
        -63,   9,  33,   0,   0,
        -66, -18,   3, -45,   0,
         78, -38,   5,  21,   0,
         19,  80,  92,   0,   0,
        -97, -70,  40,   9,   0,
        -32,  36,  72,  52,   0,
        -21,  95,   0,   0,   0,
          0,   0,   0,   0,   0
    };
    EIMatrix_set_col_idx(&ei_mat, mat_cols, ARRAY_SIZE(mat_cols));
    EIMatrix_set_data(&ei_mat, mat_data, ARRAY_SIZE(mat_data));

    DIAGMatrix diag_mat = EI_to_DIAG(&ei_mat);
    EIMatrix_free(&ei_mat);
    const sidx_t true_diag_offset[] = { -12, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7 };
    const fp_t true_diag_data[] = {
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

    SparseMatrix sp_mat = diag_mat.sparse_matrix(&diag_mat);
    if (sp_mat.nnz(&sp_mat) != nnz) return fail_test(__LINE__);
    if (diag_mat.ndiags != ndiags) return fail_test(__LINE__);
    if (memcmp(diag_mat.offset, true_diag_offset, ARRAY_SIZE(true_diag_offset) * sizeof(sidx_t)) != 0) return fail_test(__LINE__);
    if (memcmp(diag_mat.data, true_diag_data, ARRAY_SIZE(true_diag_data) * sizeof(fp_t)) != 0) return fail_test(__LINE__);

    DIAGMatrix_free(&diag_mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

