// pcg.c: Source file implementing the Preconditioned Conjugate Gradient solver.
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

#include <stdio.h>
#include <stdlib.h>

PCG PCG_init(const PCGOptions options) {
    PCG result = {
        .options = options,
        .solver = PCG_solver,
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

static void CG_step(
    const SparseMatrix* matrix,
    Vector* guess,
    Vector* residual,
    Vector* search,
    Vector* work_vector
) {
    // Ap = A @ p
    matrix->matvec(matrix, search, work_vector);
    // rdr = r.dot(r)
    const fp_t res_product = Vector_dot(residual, residual);
    // alpha = rdr / p.dot(Ap)
    const fp_t guess_step = res_product / Vector_dot(work_vector, search);
    // x += alpha * p
    Vector_axby(1.0, guess, guess_step, search, guess);
    // r -= alpha * Ap
    Vector_axby(1.0, residual, -guess_step, work_vector, residual);
    // beta = r.dot(r) / rdr
    const fp_t search_step = Vector_dot(residual, residual) / res_product;
    // p = r + beta * p
    Vector_axby(1.0, residual, search_step, search, search);
}

SolverResult CG_solve(
    const PCG* self,
    const SparseMatrix* matrix,
    const Vector* rhs,
    Vector* guess
) {
    // Initialize vectors
    Vector residual = Vector_empty(rhs->length);
    Vector search = Vector_empty(rhs->length);
    Vector work_vector = Vector_empty(rhs->length);
    compute_residual(matrix, guess, rhs, &residual);
    Vector_copy_Vector(&search, &residual);

    SolverResult result = {
        .converged = false,
        .iterations = self->options.max_iter,
    };
    for (size_t iter = 0; iter < self->options.max_iter; iter++) {
        CG_step(
            matrix,
            guess,
            &residual,
            &search,
            &work_vector
        );
        result.residual_norm = Vector_norm(&residual);
        if (result.residual_norm < self->options.rel_tol * Vector_norm(guess)) {
            result.converged = true;
            result.iterations = iter + 1;
            break;
        }
    }

    Vector_free(&residual);
    Vector_free(&search);
    Vector_free(&work_vector);

    return result;
}

static void PCG_step(
    const SparseMatrix* matrix,
    Vector* guess,
    Vector* residual,
    Vector* search,
    Vector* work_vector,
    const Preconditioner* precon
) {
    // Ap = A @ p
    matrix->matvec(matrix, search, work_vector);
    // rdr = r.dot(r)
    const fp_t res_product = Vector_dot(residual, residual);
    // alpha = rdr / p.dot(Ap)
    const fp_t guess_step = res_product / Vector_dot(work_vector, search);
    // x += alpha * p
    Vector_axby(1.0, guess, guess_step, search, guess);
    // r -= alpha * precon.apply_left_inverse(Ap)
    // NOTE: Assumes left_precondition doesn't overwrite work_vector[i] until it's no longer needed
    precon->left_precondition(precon, work_vector, work_vector);
    Vector_axby(1.0, residual, -guess_step, work_vector, residual);
    // beta = r.dot(r) / rdr
    const fp_t search_step = Vector_dot(residual, residual) / res_product;
    // p = precon.apply_right_inverse(r) + beta * p
    precon->left_precondition(precon, residual, work_vector);
    Vector_axby(1.0, work_vector, search_step, search, search);
}

SolverResult PCG_solve(
    void* ptr,
    const SparseMatrix* matrix,
    const Vector* rhs,
    Vector* guess
) {
    // Check dimensions
    if (matrix->nrows(matrix) != matrix->ncols(matrix)) {
        fprintf(
            stderr,
            __FILE__ "/PCG_solve: Matrix not square (%zu rows != %zu cols)",
            matrix->nrows(matrix),
            matrix->ncols(matrix)
        );
        fflush(stderr);
        exit(1);
    }
    if (matrix->nrows(matrix) != rhs->length) {
        fprintf(
            stderr,
            __FILE__ "/PCG_solve: Matrix dimensions don't match right-hand side (%zu != %zu)",
            matrix->nrows(matrix),
            rhs->length
        );
        fflush(stderr);
        exit(1);
    }
    if (guess->length != rhs->length) {
        fprintf(
            stderr,
            __FILE__ "/PCG_solve: Solution vector dimension doesn't match right-hand side (%zu != %zu)",
            guess->length,
            rhs->length
        );
        fflush(stderr);
        exit(1);
    }
    const PCG* self = (PCG*) ptr;
    // If no preconditioner is specified, just do regular CG
    if (self->options.preconditioner == NULL) return CG_solve(self, matrix, rhs, guess);
    // Initialize vectors
    Vector residual = Vector_empty(rhs->length);
    Vector search = Vector_empty(rhs->length);
    Vector work_vector = Vector_empty(rhs->length);
    compute_residual(matrix, guess, rhs, &residual);
    // NOTE: Assumes left_precondition doesn't overwrite residual[i] until it's no longer needed
    self->options.preconditioner->left_precondition(
        self->options.preconditioner,
        &residual,
        &residual
    );
    self->options.preconditioner->right_precondition(
        self->options.preconditioner,
        &residual,
        &search
    );

    SolverResult result = {
        .converged = false,
        .iterations = self->options.max_iter,
    };
    for (size_t iter = 0; iter < self->options.max_iter; iter++) {
        PCG_step(
            matrix,
            guess,
            &residual,
            &search,
            &work_vector,
            self->options.preconditioner
        );
        result.residual_norm = Vector_norm(&residual);
        if (result.residual_norm < self->options.rel_tol * Vector_norm(guess)) {
            result.converged = true;
            result.iterations = iter + 1;
            break;
        }
    }

    Vector_free(&residual);
    Vector_free(&search);
    Vector_free(&work_vector);

    return result;
}

Solver PCG_solver(PCG* self) {
    Solver result = INIT_SOLVER_INTERFACE;
    SolverVTable result_vtable = {
        .impl_ptr = self,
        .solve_impl = PCG_solve,
    };
    result.vtable = result_vtable;

    return result;
}
