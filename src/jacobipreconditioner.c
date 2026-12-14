// jacobipreconditioner.c: Source file implementing the Jacobi preconditioner.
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
#include "sparsec_preconditioners.h"
#include <stdlib.h>
#include <math.h>

JacobiPreconditioner JacobiPreconditioner_init(const SparseMatrix* mat) {
    JacobiPreconditioner result = {
        .size = mat->nrows(mat),
        .diag = (fp_t*) malloc(mat->nrows(mat) * sizeof(fp_t)),

        .preconditioner = JacobiPreconditioner_preconditioner
    };

    return result;
}

void JacobiPreconditioner_free(JacobiPreconditioner* precon) {
    if (precon->diag != NULL) {
        free(precon->diag);
        precon->diag = NULL;
    }
}

void Jacobi_compute_preconditioner(void* ptr, const SparseMatrix* mat) {
    JacobiPreconditioner* self = (JacobiPreconditioner*) ptr;
    for (idx_t i = 0; i < self->size; i++) {
        const fp_t diag_val = mat->get(mat, i, i);
        if (diag_val != 0) self->diag[i] = 1. / sqrt(fabs(diag_val));
        else self->diag[i] = 1;
    }
}

// Symmetric version of Jacobi preconditioner, so left and right are identical
void Jacobi_left_precondition(const void* ptr, const Vector* in, Vector* out) {
    const JacobiPreconditioner* self = (JacobiPreconditioner*) ptr;
    for (idx_t i = 0; i < self->size; i++) out->array[i] = in->array[i] * self->diag[i];
}

// Symmetric version of Jacobi preconditioner, so left and right are identical
void Jacobi_right_precondition(const void* ptr, const Vector* in, Vector* out) {
    const JacobiPreconditioner* self = (JacobiPreconditioner*) ptr;
    for (idx_t i = 0; i < self->size; i++) out->array[i] = in->array[i] * self->diag[i];
}

Preconditioner JacobiPreconditioner_preconditioner(JacobiPreconditioner* self) {
    Preconditioner result = INIT_PRECONDITIONER_INTERFACE;

    PreconditionerVTable result_vtable = {
        .impl_ptr = self,
        .compute_preconditioner_impl = Jacobi_compute_preconditioner,
        .left_precondition_impl = Jacobi_left_precondition,
        .right_precondition_impl = Jacobi_right_precondition,
    };
    result.vtable = result_vtable;

    return result;
}

