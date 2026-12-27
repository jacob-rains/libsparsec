// eimatrix.c: Source file implementing the Ellpack-Itpack matrix representation.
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

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

EIMatrix EIMatrix_init(
    const idx_t nrows,
    const idx_t ncols,
    const idx_t width
) {
    EIMatrix result = {
        .width = width,
        .nrows = nrows,
        .ncols = ncols,

        .col_idx = (idx_t*) calloc(width * nrows, sizeof(idx_t)),
        .data = (fp_t*) calloc(width * nrows, sizeof(fp_t)),

        .sparse_matrix = EIMatrix_sparse_matrix
    };

    return result;
}

void EIMatrix_set_col_idx(
    EIMatrix* mat,
    const idx_t* col_indices,
    const idx_t size
) {
    if (mat->width * mat->nrows != size) {
        fprintf(
            stderr,
            __FILE__ "/EIMatrix_set_col_idx: Dimension mismatch (%zu != %zu)\n",
            mat->width * mat->nrows,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->col_idx, col_indices, size * sizeof(idx_t));
}

void EIMatrix_set_data(
    EIMatrix* mat,
    const fp_t* data,
    const idx_t size
) {
    if (mat->width * mat->nrows != size) {
        fprintf(
            stderr,
            __FILE__ "/EIMatrix_set_data: Dimension mismatch (%zu != %zu)\n",
            mat->width * mat->nrows,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->data, data, size * sizeof(fp_t));
}

void EIMatrix_free(EIMatrix* mat) {
    if (mat->col_idx != NULL) {
        free(mat->col_idx);
        mat->col_idx = NULL;
    }
    if (mat->data != NULL) {
        free(mat->data);
        mat->data = NULL;
    }
    mat->nrows = 0;
    mat->ncols = 0;
    mat->width = 0;
}

idx_t EIMatrix_nrows(const void* ptr) {
    const EIMatrix* self = (EIMatrix*) ptr;
    return self->nrows;
}

idx_t EIMatrix_ncols(const void* ptr) {
    const EIMatrix* self = (EIMatrix*) ptr;
    return self->ncols;
}

idx_t EIMatrix_nnz(const void* ptr) {
    const EIMatrix* self = (EIMatrix*) ptr;
    idx_t nnz = 0;
    for (idx_t i = 0; i < self->width * self->nrows; i++) {
        nnz += (self->data[i] != 0);
    }
    return nnz;
}

fp_t EIMatrix_get(const void* ptr, const idx_t row, const idx_t col) {
    const EIMatrix* self = (EIMatrix*) ptr;

    // We could use a binary search for this structure as well,
    // but since width is likely really small it won't make that
    // much of a difference
    const idx_t row_ptr = row * self->width;
    for (idx_t col_i = 0; col_i < self->width; col_i++) {
        if (self->col_idx[row_ptr + col_i] == col) {
            return self->data[row_ptr + col_i];
        }
    }

    return 0;
}

fp_t EIMatrix_compression_ratio(const void* ptr) {
    const EIMatrix* self = (EIMatrix*) ptr;
    return 2 * (((fp_t) self->width) * ((fp_t) self->nrows))
        / (((fp_t) self->nrows) * ((fp_t) self->ncols));
}

MatvecError EIMatrix_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const EIMatrix* self = (EIMatrix*) ptr;
    if (self->ncols != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->nrows != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    for (idx_t row_i = 0; row_i < self->nrows; row_i++) {
        fp_t val_i = 0;
        const idx_t row_ptr = row_i * self->width;
        for (idx_t col_j = 0; col_j < self->width; col_j++) {
            val_i +=
                self->data[row_ptr + col_j]
                * in_vec->array[self->col_idx[row_ptr + col_j]];
        }
        out_vec->array[row_i] = val_i;
    }
    return NO_ERROR;
}

MatvecError EIMatrix_transpose_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const EIMatrix* self = (EIMatrix*) ptr;
    if (self->nrows != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->ncols != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    Vector_set_zero(out_vec);
    for (idx_t row_i = 0; row_i < self->nrows; row_i++) {
        const idx_t row_ptr = row_i * self->width;
        for (idx_t col_j = 0; col_j < self->width; col_j++) {
            out_vec->array[self->col_idx[row_ptr + col_j]] +=
                self->data[row_ptr + col_j] * in_vec->array[row_i];
        }
    }
    return NO_ERROR;
}

SparseMatrix EIMatrix_sparse_matrix(const EIMatrix* self) {
    SparseMatrix result = INIT_SPARSEMATRIX_INTERFACE;
    SparseMatrixVTable result_vtable = {
        .impl_ptr = self,
        .nrows_impl = EIMatrix_nrows,
        .ncols_impl = EIMatrix_ncols,
        .nnz_impl = EIMatrix_nnz,
        .get_impl = EIMatrix_get,
        .compression_ratio_impl = EIMatrix_compression_ratio,
        .matvec_impl = EIMatrix_matvec,
        .transpose_matvec_impl = EIMatrix_transpose_matvec
    };
    result.vtable = result_vtable;

    return result;
}
