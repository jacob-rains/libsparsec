// pbicgstab.c: Source file implementing the Preconditioned Biconjugate
// Gradient Stabilized solver.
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

PBiCGStab PBiCGStab_init(const PBiCGStabOptions options) {
    PBiCGStab result = {
        .options = options,
        .solver = PBiCGStab_solver,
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

static void BiCGStab_step(
    const SparseMatrix* matrix,
    Vector* guess,
    Vector* residual,
    const Vector* residual_0,
    Vector* search,
    Vector* work_vector_1,
    Vector* work_vector_2
) {
    // Ap = A @ p
    matrix->matvec(matrix, search, work_vector_1);
    // rdr: float = r.dot(r0)
    const fp_t res_product = Vector_dot(residual, residual_0);
    // alpha = rdr / dot(Ap, r0)
    const fp_t guess_step = res_product / Vector_dot(work_vector_1, residual_0);
    // s = r - alpha * Ap
    Vector_axby(1.0, residual, -guess_step, work_vector_1, residual);
    // As = A @ s
    matrix->matvec(matrix, residual, work_vector_2);
    // omega = dot(As, s) / dot(As, As)
    const fp_t grad_step = Vector_dot(work_vector_2, residual)
                         / Vector_dot(work_vector_2, work_vector_2);
    // x += alpha * p + omega * s
    for (idx_t i = 0; i < guess->length; i++) {
        guess->array[i] +=
            guess_step * search->array[i] + grad_step * residual->array[i];
    }
    // r = s - omega * As
    Vector_axby(1.0, residual, -grad_step, work_vector_2, residual);
    // beta = dot(r, r0) * alpha / (rdr * omega)
    const fp_t search_step = Vector_dot(residual, residual_0) * guess_step
                           / (res_product * grad_step);
    // p = r + beta * (p - omega * Ap)
    for (idx_t i = 0; i < search->length; i++) {
        search->array[i] = residual->array[i] + search_step * (
            search->array[i] - grad_step * work_vector_1->array[i]
        );
    }
}

SolverResult BiCGStab_solve(
    const PBiCGStab* self,
    const SparseMatrix* matrix,
    const Vector* rhs,
    Vector* guess
) {
    // Initialize vectors
    Vector residual = Vector_empty(rhs->length);
    Vector residual_0 = Vector_empty(rhs->length);
    Vector search = Vector_empty(rhs->length);
    Vector work_vector_1 = Vector_empty(rhs->length);
    Vector work_vector_2 = Vector_empty(rhs->length);
    compute_residual(matrix, guess, rhs, &residual);
    Vector_copy_Vector(&residual_0, &residual);
    Vector_copy_Vector(&search, &residual);

    SolverResult result = {
        .converged = false,
        .iterations = self->options.max_iter,
    };
    for (size_t iter = 0; iter < self->options.max_iter; iter++) {
        BiCGStab_step(
            matrix,
            guess,
            &residual,
            &residual_0,
            &search,
            &work_vector_1,
            &work_vector_2
        );
        result.residual_norm = Vector_norm(&residual);
        if (result.residual_norm < self->options.rel_tol * Vector_norm(guess)) {
            result.converged = true;
            result.iterations = iter + 1;
            break;
        }
    }

    Vector_free(&residual);
    Vector_free(&residual_0);
    Vector_free(&search);
    Vector_free(&work_vector_1);
    Vector_free(&work_vector_2);

    return result;
}

static void PBiCGStab_step(
    const SparseMatrix* matrix,
    Vector* guess,
    Vector* residual,
    const Vector* residual_0,
    Vector* search,
    Vector* work_vector_1,
    Vector* work_vector_2,
    Vector* work_vector_3,
    Vector* work_vector_4,
    Vector* work_vector_5,
    const Preconditioner* precon
) {
    // pt -> work_vector_3 = precon.apply_inverse(p)
    precon->precondition(precon, search, work_vector_3);
    // Apt -> work_vector_1 = A @ pt
    matrix->matvec(matrix, work_vector_3, work_vector_1);
    // rdr -> res_product = r.dot(r0)
    const fp_t res_product = Vector_dot(residual, residual_0);
    // alpha -> guess_step = rdr / Apt.dot(r0)
    const fp_t guess_step = res_product / Vector_dot(work_vector_1, residual_0);
    // s -> residual = r - alpha * Apt
    Vector_axby(1.0, residual, -guess_step, work_vector_1, residual);
    // x += alpha * pt
    Vector_axby(1.0, guess, guess_step, work_vector_3, guess);
    // precon.apply_left_inverse(s) -> work_vector_4
    precon->left_precondition(precon, residual, work_vector_4);
    // st -> work_vector_3 = precon.apply_inverse(s)
    precon->right_precondition(precon, work_vector_4, work_vector_3);
    // Ast -> work_vector_2 = A @ st
    matrix->matvec(matrix, work_vector_3, work_vector_2);
    // kit -> work_vector_5 = precon.apply_left_inverse(Ast)
    precon->left_precondition(precon, work_vector_2, work_vector_5);
    // omega -> grad_step = kit.dot(precon.apply_left_inverse(s)) / kit.dot(kit)
    const fp_t grad_step = Vector_dot(work_vector_5, work_vector_4) 
                         / Vector_dot(work_vector_5, work_vector_5);
    // x += omega * st
    Vector_axby(1.0, guess, grad_step, work_vector_3, guess);
    // r = s - omega * Ast
    Vector_axby(1.0, residual, -grad_step, work_vector_2, residual);
    // beta = r.dot(r0) * alpha / (rdr * omega)
    const fp_t search_step = Vector_dot(residual, residual_0) * guess_step 
                           / (res_product * grad_step);
    // p = r + beta * (p - omega * Apt)
    for (idx_t i = 0; i < search->length; i++) {
        search->array[i] = residual->array[i] + search_step * (
            search->array[i] - grad_step * work_vector_1->array[i]
        );
    }
}

SolverResult PBiCGStab_solve(
    void* ptr,
    const SparseMatrix* matrix,
    const Vector* rhs,
    Vector* guess
) {
    // Check dimensions
    if (matrix->nrows(matrix) != matrix->ncols(matrix)) {
        fprintf(
            stderr,
            __FILE__ "/PBiCGStab_solve: Matrix not square (%zu rows != %zu cols)",
            matrix->nrows(matrix),
            matrix->ncols(matrix)
        );
        fflush(stderr);
        exit(1);
    }
    if (matrix->nrows(matrix) != rhs->length) {
        fprintf(
            stderr,
            __FILE__ "/PBiCGStab_solve: Matrix dimensions don't match right-hand side (%zu != %zu)",
            matrix->nrows(matrix),
            rhs->length
        );
        fflush(stderr);
        exit(1);
    }
    if (guess->length != rhs->length) {
        fprintf(
            stderr,
            __FILE__ "/PBiCGStab_solve: Solution vector dimension doesn't match right-hand side (%zu != %zu)",
            guess->length,
            rhs->length
        );
        fflush(stderr);
        exit(1);
    }
    const PBiCGStab* self = (PBiCGStab*) ptr;
    // If no preconditioner is specified, just do regular BiCGStab
    if (self->options.preconditioner == NULL) return BiCGStab_solve(self, matrix, rhs, guess);
    // Initialize vectors
    Vector residual = Vector_empty(rhs->length);
    Vector residual_0 = Vector_empty(rhs->length);
    Vector search = Vector_empty(rhs->length);
    Vector work_vector_1 = Vector_empty(rhs->length);
    Vector work_vector_2 = Vector_empty(rhs->length);
    Vector work_vector_3 = Vector_empty(rhs->length);
    Vector work_vector_4 = Vector_empty(rhs->length);
    Vector work_vector_5 = Vector_empty(rhs->length);
    compute_residual(matrix, guess, rhs, &residual);
    Vector_copy_Vector(&residual_0, &residual);
    Vector_copy_Vector(&search, &residual);

    SolverResult result = {
        .converged = false,
        .iterations = self->options.max_iter,
    };
    for (size_t iter = 0; iter < self->options.max_iter; iter++) {
        PBiCGStab_step(
            matrix,
            guess,
            &residual,
            &residual_0,
            &search,
            &work_vector_1,
            &work_vector_2,
            &work_vector_3,
            &work_vector_4,
            &work_vector_5,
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
    Vector_free(&residual_0);
    Vector_free(&search);
    Vector_free(&work_vector_1);
    Vector_free(&work_vector_2);
    Vector_free(&work_vector_3);
    Vector_free(&work_vector_4);
    Vector_free(&work_vector_5);

    return result;
}

Solver PBiCGStab_solver(PBiCGStab* self) {
    Solver result = INIT_SOLVER_INTERFACE;
    SolverVTable result_vtable = {
        .impl_ptr = self,
        .solve_impl = PBiCGStab_solve,
    };
    result.vtable = result_vtable;

    return result;
}
