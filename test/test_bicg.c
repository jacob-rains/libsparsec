// test_bicg.c: Source file defining unit and ensemble tests for the Biconjugate
// Gradient algorithm.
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
    COOMatrix_set_row_idx(&mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));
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
    Vector_copy_array(&guess, init_guess_array, ARRAY_SIZE(init_guess_array));
    Vector_copy_array(&true_step_result, true_step_result_array, ARRAY_SIZE(true_step_result_array));
    Vector_copy_array(&rhs, rhs_array, ARRAY_SIZE(rhs_array));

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
    Vector_free(&guess);
    Vector_free(&rhs);
    Vector_free(&true_step_result);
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
    COOMatrix_set_row_idx(&mat, mat_rows, ARRAY_SIZE(mat_rows));
    COOMatrix_set_col_idx(&mat, mat_cols, ARRAY_SIZE(mat_cols));
    COOMatrix_set_data(&mat, mat_data, ARRAY_SIZE(mat_data));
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
    Vector_copy_array(&guess, init_guess_array, ARRAY_SIZE(init_guess_array));
    Vector_copy_array(&rhs, rhs_array, ARRAY_SIZE(rhs_array));
    Vector_copy_array(&true_solution, true_solution_array, ARRAY_SIZE(true_solution_array));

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
    Vector_free(&guess);
    Vector_free(&rhs);
    Vector_free(&true_solution);
    COOMatrix_free(&mat);

    printf(ANSI_COLOR_GREEN "Success.\n" ANSI_COLOR_RESET);
    return PASS;
}

