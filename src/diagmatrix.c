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

static inline idx_t idx_t_max(const idx_t a, const idx_t b) {
    return (a > b ? a : b);
}

static inline sidx_t sidx_t_min(const sidx_t a, const sidx_t b) {
    return (a < b ? a : b);
}

static inline sidx_t sidx_t_max(const sidx_t a, const sidx_t b) {
    return (a > b ? a : b);
}

static inline idx_t sidx_t_abs(const sidx_t a) {
    return (a < 0 ? -a : a);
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
            __FILE__ "/DIAGMatrix_set_offset: Dimension mismatch (%zu != %zu)\n",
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
    idx_t nnz = 0;
    for (idx_t i = 0; i < self->mindim * self->ndiags; i++) {
        nnz += (self->data[i] != 0);
    }
    return nnz;
}

fp_t DIAGMatrix_get(const void* ptr, const idx_t row, const idx_t col) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
    const sidx_t off = (sidx_t) col - (sidx_t) row;
    for (idx_t i = 0; i < self->ndiags; i++) {
        if (off == self->offset[i]) {
            return self->data[i * self->mindim + idx_t_min(row, col)];
        }
    }

    return 0;
}

fp_t DIAGMatrix_compression_ratio(const void* ptr) {
    const DIAGMatrix* self = (DIAGMatrix*) ptr;
    return (((fp_t) self->mindim + 1) * ((fp_t) self->ndiags))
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
    memset(out_vec->array, 0, out_vec->length * sizeof(fp_t));
    for (idx_t idiag = 0; idiag < self->ndiags; idiag++) {
        const sidx_t off = self->offset[idiag];
        // First element of input vector
        const idx_t in_start = (idx_t) sidx_t_max(0, off);
        // Final element of input vector
        const idx_t in_stop = (idx_t) (
            sidx_t_min(0, off) + (sidx_t) self->mindim
        );
        // First element of output vector
        const idx_t out_start = (idx_t) (-1 * sidx_t_min(0, off));
        // Offset into data array for current diagonal
        const idx_t data_off = idiag * self->mindim;
        for (idx_t idx = 0; idx < (in_stop - in_start); idx++) {
            out_vec->array[out_start + idx] +=
                self->data[data_off + idx] * in_vec->array[in_start + idx];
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
    for (idx_t idiag = 0; idiag < self->ndiags; idiag++) {
        const sidx_t off = -self->offset[idiag];
        // First element of input vector
        const idx_t in_start = (idx_t) sidx_t_max(0, off);
        // Final element of input vector
        const idx_t in_stop = (idx_t) (
            sidx_t_min(0, off) + (sidx_t) self->mindim
        );
        // First element of output vector
        const idx_t out_start = (idx_t) (-1 * sidx_t_min(0, off));
        // Offset into data array for current diagonal
        const idx_t data_off = idiag * self->mindim;
        for (idx_t idx = 0; idx < (in_stop - in_start); idx++) {
            out_vec->array[out_start + idx] += 
                self->data[data_off + idx] * in_vec->array[in_start + idx];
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
