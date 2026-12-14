// bicg.c: Source file implementing the Biconjugate Gradient solver.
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
#include "sparsec_solvers.h"
#include "sparsec_sparsematrix.h"

BiCG BiCG_init(const BiCGOptions options) {
    BiCG result = {
        .options = options,
        .solver = BiCG_solver,
    };

    return result;
}

static void compute_residual(
    const SparseMatrix* matrix,
    const Vector* soln,
    const Vector* rhs,
    Vector* result
) {
    matrix->matvec(matrix, soln, result);
    for (idx_t i = 0; i < result->length; i++) {
        result->array[i] = rhs->array[i] - result->array[i];
    }
}

static void BiCG_step(
    const SparseMatrix* matrix,
    Vector* guess,
    Vector* residual,
    Vector* residual_t,
    Vector* search,
    Vector* search_t,
    Vector* work_vector
) {
    // Ap = A @ p
    matrix->matvec(matrix, search, work_vector);
    // rdr = r.dot(rt)
    const fp_t res_product = Vector_dot(residual, residual_t);
    // alpha = rdr / Ap.dot(pt)
    const fp_t guess_step = res_product / Vector_dot(work_vector, search_t);
    // x += alpha * p
    Vector_axby(1.0, guess, guess_step, search, guess);
    // r -= alpha * Ap
    Vector_axby(1.0, residual, -guess_step, work_vector, residual);
    // Apt = A.conj().T @ pt
    matrix->transpose_matvec(matrix, search_t, work_vector);
    // rt -= alpha * Apt
    Vector_axby(1.0, residual_t, -guess_step, work_vector, residual_t);
    // beta = r.dot(rt) / rdr
    const fp_t search_step = Vector_dot(residual, residual_t) / res_product;
    // p = r + beta * p
    Vector_axby(1.0, residual, search_step, search, search);
    // pt = rt + beta * pt
    Vector_axby(1.0, residual_t, search_step, search_t, search_t);
}

SolverResult BiCG_solve(
    void* ptr,
    const SparseMatrix* matrix,
    const Vector* rhs,
    Vector* guess
) {
    const BiCG* self = (BiCG*) ptr;
    // Initialize vectors
    Vector residual = Vector_empty(rhs->length);
    Vector residual_t = Vector_empty(rhs->length);
    Vector search = Vector_empty(rhs->length);
    Vector search_t = Vector_empty(rhs->length);
    Vector work_vector = Vector_empty(rhs->length);
    compute_residual(matrix, guess, rhs, &residual);
    Vector_copy_Vector(&residual_t, &residual);
    Vector_copy_Vector(&search, &residual);
    Vector_copy_Vector(&search_t, &residual_t);

    SolverResult result = {
        .converged = false,
        .iterations = self->options.max_iter,
    };
    for (size_t iter = 0; iter < self->options.max_iter; iter++) {
        BiCG_step(
            matrix,
            guess,
            &residual,
            &residual_t,
            &search,
            &search_t,
            &work_vector
        );
        result.residual_norm = Vector_norm(&residual);
        if (result.residual_norm < self->options.rel_tol * Vector_norm(guess)) {
            result.converged = true;
            result.iterations = iter + 1;
            break;
        }
    }

    Vector_deinit(&residual);
    Vector_deinit(&residual_t);
    Vector_deinit(&search);
    Vector_deinit(&search_t);
    Vector_deinit(&work_vector);

    return result;
}

Solver BiCG_solver(BiCG* self) {
    Solver result = INIT_SOLVER_INTERFACE;
    SolverVTable result_vtable = {
        .impl_ptr = self,
        .solve_impl = BiCG_solve,
    };
    result.vtable = result_vtable;

    return result;
}
