// preconditioners.h: Header file defining Preconditioner interface and
// implementations.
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
#ifndef PRECONDITIONERS_H_
#define PRECONDITIONERS_H_

#include "sparsematrix.h"

typedef struct {
    void* impl_ptr;
    void(*compute_preconditioner_impl)(void*, const SparseMatrix*);
    void(*left_precondition_impl)(const void*, const Vector*, Vector*);
    void(*right_precondition_impl)(const void*, const Vector*, Vector*);
} PreconditionerVTable;

typedef struct {
    PreconditionerVTable vtable;

    void(*compute_preconditioner)(void*, const SparseMatrix*);
    void(*precondition)(const void*, const Vector*, Vector*);
    void(*left_precondition)(const void*, const Vector*, Vector*);
    void(*right_precondition)(const void*, const Vector*, Vector*);
} Preconditioner;

static inline void Preconditioner_compute_preconditioner(void* ptr, const SparseMatrix* mat) {
    Preconditioner* self = (Preconditioner*) ptr;
    self->vtable.compute_preconditioner_impl(self->vtable.impl_ptr, mat);
}

static inline void Preconditioner_left_precondition(const void* ptr, const Vector* vec, Vector* out) {
    const Preconditioner* self = (Preconditioner*) ptr;
    self->vtable.left_precondition_impl(self->vtable.impl_ptr, vec, out);
}

static inline void Preconditioner_right_precondition(const void* ptr, const Vector* vec, Vector* out) {
    const Preconditioner* self = (Preconditioner*) ptr;
    self->vtable.right_precondition_impl(self->vtable.impl_ptr, vec, out);
}

// Applies left then right preconditioner
static inline void Preconditioner_precondition(const void* ptr, const Vector* vec, Vector* out) {
    const Preconditioner* self = (Preconditioner*) ptr;
    self->vtable.left_precondition_impl(self->vtable.impl_ptr, vec, out);
    // NOTE: This assumes out[i] is only overwritten when it is no longer needed.
    // This assumption may not always hold
    self->vtable.right_precondition_impl(self->vtable.impl_ptr, out, out);
}

#define INIT_PRECONDITIONER_INTERFACE { \
    .compute_preconditioner = Preconditioner_compute_preconditioner, \
    .precondition = Preconditioner_precondition, \
    .left_precondition = Preconditioner_left_precondition, \
    .right_precondition = Preconditioner_right_precondition, \
}

typedef struct {
    idx_t size;
    fp_t* diag;

    Preconditioner(*preconditioner)(void*);
} JacobiPreconditioner;

extern JacobiPreconditioner JacobiPreconditioner_init(const SparseMatrix*);
extern void JacobiPreconditioner_free(JacobiPreconditioner*);

extern Preconditioner JacobiPreconditioner_preconditioner(void*);

#endif // PRECONDITIONERS_H_
