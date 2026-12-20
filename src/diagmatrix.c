// diagmatrix.c: Source file implementing the Diagonal Matrix representation.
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

static inline idx_t idx_t_min(const idx_t a, const idx_t b) {
    return (a < b ? a : b);
}

DIAGMatrix DIAGMatrix_init(
    const idx_t nrows,
    const idx_t ncols,
    const idx_t ndiags
) {
    const idx_t mindim = idx_t_min(nrows, ncols);
    DIAGMatrix result = {
        .ndiags = ndiags,
        .nrows = nrows,
        .ncols = ncols,
        .mindim = mindim,

        .offset = (sidx_t*) calloc(ndiags, sizeof(sidx_t)),
        .data = (fp_t*) malloc(mindim * ndiags * sizeof(fp_t)),

        .sparse_matrix = DIAGMatrix_sparse_matrix
    };

    return result;
}

void DIAGMatrix_set_offset(
    DIAGMatrix* mat,
    const sidx_t* offset,
    const idx_t size
) {
    if (mat->ndiags != size) {
        fprintf(
            stderr,
            __FILE__ "/DIAGMatrix_set_row_ptrs: Dimension mismatch (%zu != %zu)\n",
            mat->ndiags,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->offset, offset, size * sizeof(sidx_t));
}

void DIAGMatrix_set_data(
    DIAGMatrix* mat,
    const fp_t* data,
    const idx_t size
) {
    if (mat->mindim * mat->ndiags != size) {
        fprintf(
            stderr,
            __FILE__ "/DIAGMatrix_set_data: Dimension mismatch (%zu != %zu)\n",
            mat->mindim * mat->ndiags,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(mat->data, data, size * sizeof(fp_t));
}

void DIAGMatrix_free(DIAGMatrix* mat) {
    if (mat->offset != NULL) {
        free(mat->offset);
        mat->offset = NULL;
    }
    if (mat->data != NULL) {
        free(mat->data);
        mat->data = NULL;
    }
    mat->nrows = 0;
    mat->ncols = 0;
    mat->ndiags = 0;
    mat->mindim = 0;
}

idx_t DIAGMatrix_nrows(const void* ptr) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
    return self->nrows;
}

idx_t DIAGMatrix_ncols(const void* ptr) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
    return self->ncols;
}

idx_t DIAGMatrix_nnz(const void* ptr) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
    return self->nonzeros;
}

fp_t DIAGMatrix_get(const void* ptr, const idx_t row, const idx_t col) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;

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

fp_t DIAGMatrix_compression_ratio(const void* ptr) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
    return (2 * ((fp_t) self->nonzeros) + ((fp_t) self->nrows) + 1)
        / (((fp_t) self->nrows) * ((fp_t) self->ncols));
}

MatvecError DIAGMatrix_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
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

MatvecError DIAGMatrix_transpose_matvec(
    const void* ptr,
    const Vector* in_vec,
    Vector* out_vec
) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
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

SparseMatrix DIAGMatrix_sparse_matrix(const DIAGMatrix* self) {
    SparseMatrix result = INIT_SPARSEMATRIX_INTERFACE;
    SparseMatrixVTable result_vtable = {
        .impl_ptr = self,
        .nrows_impl = DIAGMatrix_nrows,
        .ncols_impl = DIAGMatrix_ncols,
        .nnz_impl = DIAGMatrix_nnz,
        .get_impl = DIAGMatrix_get,
        .compression_ratio_impl = DIAGMatrix_compression_ratio,
        .matvec_impl = DIAGMatrix_matvec,
        .transpose_matvec_impl = DIAGMatrix_transpose_matvec
    };
    result.vtable = result_vtable;

    return result;
}
