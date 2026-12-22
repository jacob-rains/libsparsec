// test_jacobipreconditioner.c: Source file defining unit and ensemble tests for
// the Jacobi preconditioner.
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
    CSRMatrix_set_row_ptrs(&mat, mat_rows, ARRAY_SIZE(mat_rows));
    CSRMatrix_set_col_idx(&mat, mat_cols, ARRAY_SIZE(mat_cols));
    CSRMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));

    // Get SparseMatrix interface from CSRMatrix
    SparseMatrix sp_mat = mat.sparse_matrix(&mat);

    // Initialize Jacobi Preconditioner
    JacobiPreconditioner jacobi_precon = JacobiPreconditioner_init(&sp_mat);

    // Get preconditioner interface
    Preconditioner precon = jacobi_precon.preconditioner(&jacobi_precon);

    // Initialize input vector
    Vector in_vec = Vector_zeros(nrows);
    const fp_t in_vec_data[] = { 1, 2, 0, -1, 3, 3 };
    Vector_copy_array(&in_vec, in_vec_data, ARRAY_SIZE(in_vec_data));

    // Initialize true result for testing
    Vector true_precon_vec = Vector_zeros(nrows);
    const fp_t true_precon_vec_data[] = { 1, 1, 0, -1, 1, 1 };
    Vector_copy_array(&true_precon_vec, true_precon_vec_data, ARRAY_SIZE(true_precon_vec_data));

    // Compute preconditioner from matrix
    precon.compute_preconditioner(&precon, &sp_mat);
    // Precondition input vector
    precon.precondition(&precon, &in_vec, &in_vec);

    // Test equality
    if (!are_close(&in_vec, &true_precon_vec)) return fail_test(__LINE__);

    // Free memory
    Vector_free(&in_vec);
    Vector_free(&true_precon_vec);
    JacobiPreconditioner_free(&jacobi_precon);
    CSRMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

