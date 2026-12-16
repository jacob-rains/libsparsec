// cscmatrix.c: Source file implementing the Compressed Sparse Column matrix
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
#include "sparsec_sparsematrix.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

CSCMatrix CSCMatrix_init(
    const idx_t nrows,
    const idx_t ncols,
    const idx_t nnz
) {
    CSCMatrix result = {
        .nonzeros = nnz,
        .nrows = nrows,
        .ncols = ncols,

        .row_idx = (idx_t*) calloc(nnz, sizeof(idx_t)),
        .col_ptrs = (idx_t*) calloc(ncols + 1, sizeof(idx_t)),
        .data = (fp_t*) malloc(nnz * sizeof(fp_t)),

        .sparse_matrix = CSCMatrix_sparse_matrix
    };

    return result;
}

void CSCMatrix_set_row_idx(
    CSCMatrix* mat,
    const idx_t* row_idx,
    const idx_t size
) {
    if (mat->nonzeros != size) {
        fprintf(
            stderr,
            __FILE__ "/CSCMatrix_set_row_idx: Dimension mismatch (%zu != %zu)\n",
            mat->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->row_idx, row_idx, size * sizeof(idx_t));
}

void CSCMatrix_set_col_ptrs(
    CSCMatrix* mat,
    const idx_t* col_ptrs,
    const idx_t size
) {
    if (mat->ncols + 1 != size) {
        fprintf(
            stderr,
            __FILE__ "/CSCMatrix_set_col_ptrs: Dimension mismatch (%zu != %zu)\n",
            mat->ncols + 1,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->col_ptrs, col_ptrs, size * sizeof(idx_t));
}

void CSCMatrix_set_data(
    CSCMatrix* mat,
    const fp_t* data,
    const idx_t size
) {
    if (mat->nonzeros != size) {
        fprintf(
            stderr,
            __FILE__ "/CSCMatrix_set_data: Dimension mismatch (%zu != %zu)\n",
            mat->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->data, data, size * sizeof(fp_t));
}

void CSCMatrix_free(CSCMatrix* mat) {
    if (mat->col_ptrs != NULL) {
        free(mat->col_ptrs);
        mat->col_ptrs = NULL;
    }
    if (mat->row_idx != NULL) {
        free(mat->row_idx);
        mat->row_idx = NULL;
    }
    if (mat->data != NULL) {
        free(mat->data);
        mat->data = NULL;
    }
    mat->nrows = 0;
    mat->ncols = 0;
    mat->nonzeros = 0;
}

idx_t CSCMatrix_nrows(const void* ptr) {
    const CSCMatrix* self = (CSCMatrix*) ptr;
    return self->nrows;
}

idx_t CSCMatrix_ncols(const void* ptr) {
    const CSCMatrix* self = (CSCMatrix*) ptr;
    return self->ncols;
}

idx_t CSCMatrix_nnz(const void* ptr) {
    const CSCMatrix* self = (CSCMatrix*) ptr;
    return self->nonzeros;
}

fp_t CSCMatrix_get(const void* ptr, const idx_t row, const idx_t col) {
    const CSCMatrix* self = (CSCMatrix*) ptr;

    idx_t left_ptr = self->col_ptrs[col];
    idx_t right_ptr = self->col_ptrs[col + 1] - 1;
    if (left_ptr == right_ptr + 1) return 0;

    idx_t guess_ptr = (left_ptr + right_ptr) >> 1;

    if (self->row_idx[left_ptr] == row) return self->data[left_ptr];
    if (self->row_idx[right_ptr] == row) return self->data[right_ptr];
    if (self->row_idx[guess_ptr] == row) return self->data[guess_ptr];

    // binary search for column index matching given column
    while (guess_ptr != left_ptr) {
        const idx_t guess_row = self->row_idx[guess_ptr];
        if (guess_row == row) return self->data[guess_ptr];
        if (guess_row > row) right_ptr = guess_ptr;
        else left_ptr = guess_ptr;
        guess_ptr = (right_ptr + left_ptr) >> 1;
    }
    return 0;
}

fp_t CSCMatrix_compression_ratio(const void* ptr) {
    const CSCMatrix* self = (CSCMatrix*) ptr;
    return (2 * ((fp_t) self->nonzeros) + ((fp_t) self->ncols) + 1)
        / (((fp_t) self->nrows) * ((fp_t) self->ncols));
}

MatvecError CSCMatrix_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const CSCMatrix* self = (CSCMatrix*) ptr;
    if (self->ncols != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->nrows != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    memset(out_vec->array, 0, out_vec->length * sizeof(fp_t));
    for (idx_t col_i = 0; col_i < self->ncols; col_i++) {
        for (idx_t row_j = self->col_ptrs[col_i]; row_j < self->col_ptrs[col_i + 1]; row_j++) {
            out_vec->array[self->row_idx[row_j]] += 
                self->data[row_j] * in_vec->array[col_i];
        }
    }
    return NO_ERROR;
}

MatvecError CSCMatrix_transpose_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const CSCMatrix* self = (CSCMatrix*) ptr;
    if (self->nrows != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->ncols != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    for (idx_t col_i = 0; col_i < self->ncols; col_i++) {
        out_vec->array[col_i] = 0;
        for (idx_t row_j = self->col_ptrs[col_i]; row_j < self->col_ptrs[col_i + 1]; row_j++) {
            out_vec->array[col_i] += 
                self->data[row_j] * in_vec->array[self->row_idx[row_j]];
        }
    }
    return NO_ERROR;
}

SparseMatrix CSCMatrix_sparse_matrix(const CSCMatrix* self) {
    SparseMatrix result = INIT_SPARSEMATRIX_INTERFACE;
    SparseMatrixVTable result_vtable = {
        .impl_ptr = self,
        .nrows_impl = CSCMatrix_nrows,
        .ncols_impl = CSCMatrix_ncols,
        .nnz_impl = CSCMatrix_nnz,
        .get_impl = CSCMatrix_get,
        .compression_ratio_impl = CSCMatrix_compression_ratio,
        .matvec_impl = CSCMatrix_matvec,
        .transpose_matvec_impl = CSCMatrix_transpose_matvec
    };
    result.vtable = result_vtable;

    return result;
}
