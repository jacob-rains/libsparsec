// coomatrix.c: Source file implementing the Sparse COOrdinate matrix
// representation.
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
#include "sparsematrix.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

COOMatrix COOMatrix_init(
    const idx_t nrows,
    const idx_t ncols,
    const idx_t nnz
) {
    COOMatrix result = {
        .nonzeros = nnz,
        .nrows = nrows,
        .ncols = ncols,

        .row_idx = (idx_t*) calloc(nnz, sizeof(idx_t)),
        .col_idx = (idx_t*) calloc(nnz, sizeof(idx_t)),
        .data = (fp_t*) malloc(sizeof(fp_t) * nnz),

        .sparse_matrix = COOMatrix_sparse_matrix
    };

    return result;
}

void COOMatrix_set_row_idx(
    COOMatrix* self,
    const idx_t* row_indices,
    const idx_t size
) {
    if (self->nonzeros != size) {
        fprintf(
            stderr,
            __FILE_NAME__ "/COOMatrix_set_row_idx: Dimension mismatch (%zu != %zu)",
            self->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(self->row_idx, row_indices, size * sizeof(idx_t));
}

void COOMatrix_set_col_idx(
    COOMatrix* self,
    const idx_t* col_indices,
    const idx_t size
) {
    if (self->nonzeros != size) {
        fprintf(
            stderr,
            __FILE_NAME__ "/COOMatrix_set_col_idx: Dimension mismatch (%zu != %zu)",
            self->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(self->col_idx, col_indices, size * sizeof(idx_t));
}

void COOMatrix_set_data(
    COOMatrix* self,
    const fp_t* data,
    const idx_t size
) {
    if (self->nonzeros != size) {
        fprintf(
            stderr,
            __FILE_NAME__ "/COOMatrix_set_data: Dimension mismatch (%zu != %zu)",
            self->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(self->data, data, size * sizeof(idx_t));
}

typedef struct {
    idx_t row;
    idx_t col;
    fp_t data;
} COOMatrixIndex;

static inline void pack_indices(const COOMatrix* mat, COOMatrixIndex* indices) {
    for (idx_t idx = 0; idx < mat->nonzeros; idx++) {
        indices[idx].row = mat->row_idx[idx];
        indices[idx].col = mat->col_idx[idx];
        indices[idx].data = mat->data[idx];
    }
}

static inline void unpack_indices(COOMatrix* mat, const COOMatrixIndex* indices) {
    for (idx_t idx = 0; idx < mat->nonzeros; idx++) {
        mat->row_idx[idx] = indices[idx].row;
        mat->col_idx[idx] = indices[idx].col;
        mat->data[idx] = indices[idx].data;
    }
}

static int unstable_row_cmp(const void* a, const void* b) {
    const COOMatrixIndex* idx_a = (const COOMatrixIndex*) a;
    const COOMatrixIndex* idx_b = (const COOMatrixIndex*) b;
    // > so smallest first
    return idx_a->row > idx_b->row;
}

static int unstable_col_cmp(const void* a, const void* b) {
    const COOMatrixIndex* idx_a = (const COOMatrixIndex*) a;
    const COOMatrixIndex* idx_b = (const COOMatrixIndex*) b;
    // > so smallest first
    return idx_a->col > idx_b->col;
}

static int stable_row_cmp(const void* a, const void* b) {
    const COOMatrixIndex* idx_a = (const COOMatrixIndex*) a;
    const COOMatrixIndex* idx_b = (const COOMatrixIndex*) b;
    // Stabilize by column
    if (idx_a->row == idx_b->row)
        return idx_a->col > idx_b->col;
    // > so smallest first
    return idx_a->row > idx_b->row;
}

static int stable_col_cmp(const void* a, const void* b) {
    const COOMatrixIndex* idx_a = (const COOMatrixIndex*) a;
    const COOMatrixIndex* idx_b = (const COOMatrixIndex*) b;
    // Stabilize by row
    if (idx_a->col == idx_b->col)
        return idx_a->row > idx_b->row;
    // > so smallest first
    return idx_a->col > idx_b->col;
}

// Sorts COOMatrix arrays by row index, in increasing order.
// Column indices are also sorted for equal row index.
void COOMatrix_sort_by_row(COOMatrix* mat) {
    COOMatrixIndex* indices = 
        (COOMatrixIndex*) malloc(mat->nonzeros * sizeof(COOMatrixIndex));
    pack_indices(mat, indices);
    // Sort by columns first.  Allowed to be unstable
    qsort(indices, mat->nonzeros, sizeof(COOMatrixIndex), unstable_col_cmp);
    // Sort by rows second.  Must be stable
    qsort(indices, mat->nonzeros, sizeof(COOMatrixIndex), stable_row_cmp);
    // Unpack indices
    unpack_indices(mat, indices);
    free(indices);
}

// Sorts COOMatrix arrays by column index, in increasing order.
// Row indices are also sorted for equal column index.
void COOMatrix_sort_by_col(COOMatrix* mat) {
    COOMatrixIndex* indices = 
        (COOMatrixIndex*) malloc(mat->nonzeros * sizeof(COOMatrixIndex));
    pack_indices(mat, indices);
    // Sort by rows first.  Allowed to be unstable
    qsort(indices, mat->nonzeros, sizeof(COOMatrixIndex), unstable_row_cmp);
    // Sort by columns second.  Must be stable
    qsort(indices, mat->nonzeros, sizeof(COOMatrixIndex), stable_col_cmp);
    // Unpack indices
    unpack_indices(mat, indices);
    free(indices);
}

void COOMatrix_free(COOMatrix* mat) {
    if (mat->row_idx != NULL) {
        free(mat->row_idx);
        mat->row_idx = NULL;
    }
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
    mat->nonzeros = 0;
}

idx_t COOMatrix_nrows(const void* ptr) {
    const COOMatrix* self = (COOMatrix*) ptr;
    return self->nrows;
}

idx_t COOMatrix_ncols(const void* ptr) {
    const COOMatrix* self = (COOMatrix*) ptr;
    return self->ncols;
}

idx_t COOMatrix_nnz(const void* ptr) {
    const COOMatrix* self = (COOMatrix*) ptr;
    return self->nonzeros;
}

fp_t COOMatrix_get(const void* ptr, const idx_t row, const idx_t col) {
    const COOMatrix* self = (COOMatrix*) ptr;
    for (idx_t nz_i = 0; nz_i < self->nonzeros; nz_i++) {
        if ((self->row_idx[nz_i] == row) && (self->col_idx[nz_i] == col))
            return self->data[nz_i];
    }
    return 0;
}

MatvecError COOMatrix_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const COOMatrix* self = (COOMatrix*) ptr;
    if (self->ncols != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->nrows != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    memset(out_vec->array, 0, out_vec->length * sizeof(fp_t));
    for (idx_t nz_i = 0; nz_i < self->nonzeros; nz_i++) {
        out_vec->array[self->row_idx[nz_i]] +=
            self->data[nz_i] * in_vec->array[self->col_idx[nz_i]];
    }
    return NO_ERROR;
}

MatvecError COOMatrix_transpose_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const COOMatrix* self = (COOMatrix*) ptr;
    if (self->nrows != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->ncols != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    memset(out_vec->array, 0, out_vec->length * sizeof(fp_t));
    for (idx_t nz_i = 0; nz_i < self->nonzeros; nz_i++) {
        out_vec->array[self->col_idx[nz_i]] +=
            self->data[nz_i] * in_vec->array[self->row_idx[nz_i]];
    }
    return NO_ERROR;
}

SparseMatrix COOMatrix_sparse_matrix(const COOMatrix* self) {
    SparseMatrix result = INIT_SPARSEMATRIX_INTERFACE;
    SparseMatrixVTable result_vtable = {
        .impl_ptr = self,
        .nrows_impl = COOMatrix_nrows,
        .ncols_impl = COOMatrix_ncols,
        .nnz_impl = COOMatrix_nnz,
        .get_impl = COOMatrix_get,
        .matvec_impl = COOMatrix_matvec,
        .transpose_matvec_impl = COOMatrix_transpose_matvec
    };
    result.vtable = result_vtable;

    return result;
}
