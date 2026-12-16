// csrmatrix.c: Source file implementing the Compressed Sparse Row matrix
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

CSRMatrix CSRMatrix_init(
    const idx_t nrows,
    const idx_t ncols,
    const idx_t nnz
) {
    CSRMatrix result = {
        .nonzeros = nnz,
        .nrows = nrows,
        .ncols = ncols,

        .row_ptrs = (idx_t*) calloc(nrows + 1, sizeof(idx_t)),
        .col_idx = (idx_t*) calloc(nnz, sizeof(idx_t)),
        .data = (fp_t*) malloc(nnz * sizeof(fp_t)),

        .sparse_matrix = CSRMatrix_sparse_matrix
    };

    return result;
}

void CSRMatrix_set_row_ptrs(
    CSRMatrix* mat,
    const idx_t* row_ptrs,
    const idx_t size
) {
    if (mat->nrows + 1 != size) {
        fprintf(
            stderr,
            __FILE__ "/CSRMatrix_set_row_ptrs: Dimension mismatch (%zu != %zu)\n",
            mat->nrows + 1,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->row_ptrs, row_ptrs, size * sizeof(idx_t));
}

void CSRMatrix_set_col_idx(
    CSRMatrix* mat,
    const idx_t* col_indices,
    const idx_t size
) {
    if (mat->nonzeros != size) {
        fprintf(
            stderr,
            __FILE__ "/CSRMatrix_set_col_idx: Dimension mismatch (%zu != %zu)\n",
            mat->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->col_idx, col_indices, size * sizeof(idx_t));
}

void CSRMatrix_set_data(
    CSRMatrix* mat,
    const fp_t* data,
    const idx_t size
) {
    if (mat->nonzeros != size) {
        fprintf(
            stderr,
            __FILE__ "/CSRMatrix_set_data: Dimension mismatch (%zu != %zu)\n",
            mat->nonzeros,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->data, data, size * sizeof(fp_t));
}

void CSRMatrix_free(CSRMatrix* mat) {
    if (mat->row_ptrs != NULL) {
        free(mat->row_ptrs);
        mat->row_ptrs = NULL;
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

idx_t CSRMatrix_nrows(const void* ptr) {
    const CSRMatrix* self = (CSRMatrix*) ptr;
    return self->nrows;
}

idx_t CSRMatrix_ncols(const void* ptr) {
    const CSRMatrix* self = (CSRMatrix*) ptr;
    return self->ncols;
}

idx_t CSRMatrix_nnz(const void* ptr) {
    const CSRMatrix* self = (CSRMatrix*) ptr;
    return self->nonzeros;
}

fp_t CSRMatrix_get(const void* ptr, const idx_t row, const idx_t col) {
    const CSRMatrix* self = (CSRMatrix*) ptr;

    idx_t left_ptr = self->row_ptrs[row];
    idx_t right_ptr = self->row_ptrs[row + 1] - 1;
    if (left_ptr == right_ptr + 1) return 0;

    idx_t guess_ptr = (left_ptr + right_ptr) >> 1;

    if (self->col_idx[left_ptr] == col) return self->data[left_ptr];
    if (self->col_idx[right_ptr] == col) return self->data[right_ptr];
    if (self->col_idx[guess_ptr] == col) return self->data[guess_ptr];

    // binary search for column index matching given column
    while (guess_ptr != left_ptr) {
        const idx_t guess_col = self->col_idx[guess_ptr];
        if (guess_col == col) return self->data[guess_ptr];
        if (guess_col > col) right_ptr = guess_ptr;
        else left_ptr = guess_ptr;
        guess_ptr = (right_ptr + left_ptr) >> 1;
    }
    return 0;
}

fp_t CSRMatrix_compression_ratio(const void* ptr) {
    const CSRMatrix* self = (CSRMatrix*) ptr;
    return (2 * ((fp_t) self->nonzeros) + ((fp_t) self->nrows) + 1)
        / (((fp_t) self->nrows) * ((fp_t) self->ncols));
}

MatvecError CSRMatrix_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const CSRMatrix* self = (CSRMatrix*) ptr;
    if (self->ncols != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->nrows != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    for (idx_t row_i = 0; row_i < self->nrows; row_i++) {
        out_vec->array[row_i] = 0;
        for (idx_t col_j = self->row_ptrs[row_i]; col_j < self->row_ptrs[row_i + 1]; col_j++) {
            out_vec->array[row_i] += 
                self->data[col_j] * in_vec->array[self->col_idx[col_j]];
        }
    }
    return NO_ERROR;
}

MatvecError CSRMatrix_transpose_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const CSRMatrix* self = (CSRMatrix*) ptr;
    if (self->nrows != in_vec->length) return INPUT_VECTOR_DIMENSION_MISMATCH;
    if (self->ncols != out_vec->length) return OUTPUT_VECTOR_DIMENSION_MISMATCH;
    memset(out_vec->array, 0, out_vec->length * sizeof(fp_t));
    for (idx_t row_i = 0; row_i < self->nrows; row_i++) {
        for (idx_t col_j = self->row_ptrs[row_i]; col_j < self->row_ptrs[row_i + 1]; col_j++) {
            out_vec->array[self->col_idx[col_j]] += 
                self->data[col_j] * in_vec->array[row_i];
        }
    }
    return NO_ERROR;
}

SparseMatrix CSRMatrix_sparse_matrix(const CSRMatrix* self) {
    SparseMatrix result = INIT_SPARSEMATRIX_INTERFACE;
    SparseMatrixVTable result_vtable = {
        .impl_ptr = self,
        .nrows_impl = CSRMatrix_nrows,
        .ncols_impl = CSRMatrix_ncols,
        .nnz_impl = CSRMatrix_nnz,
        .get_impl = CSRMatrix_get,
        .compression_ratio_impl = CSRMatrix_compression_ratio,
        .matvec_impl = CSRMatrix_matvec,
        .transpose_matvec_impl = CSRMatrix_transpose_matvec
    };
    result.vtable = result_vtable;

    return result;
}
