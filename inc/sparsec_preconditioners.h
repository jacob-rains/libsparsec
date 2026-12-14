// sparsec_preconditioners.h: Header file defining Preconditioner interface and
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
#ifndef SPARSEC_PRECONDITIONERS_H_
#define SPARSEC_PRECONDITIONERS_H_

#include "sparsec_sparsematrix.h"

typedef struct {
    void* impl_ptr;
    void(*compute_preconditioner_impl)(void*, const SparseMatrix*);
    void(*left_precondition_impl)(const void*, const Vector*, Vector*);
    void(*right_precondition_impl)(const void*, const Vector*, Vector*);
} PreconditionerVTable;

struct PreconditionerStruct;
typedef struct PreconditionerStruct Preconditioner;

struct PreconditionerStruct {
    PreconditionerVTable vtable;

    void(*compute_preconditioner)(Preconditioner* self, const SparseMatrix* mat);
    void(*precondition)(const Preconditioner* self, const Vector* in, Vector* out);
    void(*left_precondition)(const Preconditioner* self, const Vector* in, Vector* out);
    void(*right_precondition)(const Preconditioner* self, const Vector* in, Vector* out);
};

static inline void Preconditioner_compute_preconditioner(Preconditioner* self, const SparseMatrix* mat) {
    self->vtable.compute_preconditioner_impl(self->vtable.impl_ptr, mat);
}

static inline void Preconditioner_left_precondition(const Preconditioner* self, const Vector* in, Vector* out) {
    self->vtable.left_precondition_impl(self->vtable.impl_ptr, in, out);
}

static inline void Preconditioner_right_precondition(const Preconditioner* self, const Vector* in, Vector* out) {
    self->vtable.right_precondition_impl(self->vtable.impl_ptr, in, out);
}

// Applies left then right preconditioner
static inline void Preconditioner_precondition(const Preconditioner* self, const Vector* in, Vector* out) {
    self->vtable.left_precondition_impl(self->vtable.impl_ptr, in, out);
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

struct JacobiPreconditionerStruct;
typedef struct JacobiPreconditionerStruct JacobiPreconditioner;

struct JacobiPreconditionerStruct {
    idx_t size;
    fp_t* diag;

    Preconditioner(*preconditioner)(JacobiPreconditioner* self);
};

extern JacobiPreconditioner JacobiPreconditioner_init(const SparseMatrix* mat);
extern void JacobiPreconditioner_free(JacobiPreconditioner* precon);

extern Preconditioner JacobiPreconditioner_preconditioner(JacobiPreconditioner* self);

#endif // SPARSEC_PRECONDITIONERS_H_
