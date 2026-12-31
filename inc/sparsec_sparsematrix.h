// sparsec_sparsematrix.h: Header file defining SparseMatrix interface and
// implementations, along with a basic Vector structure.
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
#ifndef SPARSEC_SPARSE_MATRIX_H_
#define SPARSEC_SPARSE_MATRIX_H_

#include <stddef.h>

// TODO: Select better integer types for these (will require adjusting printf
// formats).
typedef size_t idx_t;
typedef ptrdiff_t sidx_t;
typedef double fp_t;

typedef struct {
    idx_t length;
    fp_t* array;
} Vector;

extern Vector Vector_empty(const idx_t size);
extern Vector Vector_zeros(const idx_t size);
extern Vector Vector_rand_uniform(const idx_t size);
extern Vector Vector_rand_normal(const idx_t size, const fp_t mean, const fp_t std);
extern void Vector_set_zero(Vector* vector);
extern void Vector_copy_array(Vector* dest, const fp_t* src, const idx_t size);
extern void Vector_copy_Vector(Vector* dest, const Vector* src);
extern void Vector_free(Vector* vector);
extern void Vector_print(const Vector* vector);

extern fp_t Vector_dot(const Vector* vector_1, const Vector* vector_2);
extern fp_t Vector_norm(const Vector* vector);
extern void Vector_scale(Vector* vector, const fp_t scalar);
extern void Vector_normalize(Vector* vector);
// Computes a * x + b * y, where a & b are scalars
// and x & y are vectors
extern void Vector_axby(
    const fp_t a,
    const Vector* x,
    const fp_t b,
    const Vector* y,
    Vector* result
);

typedef enum {
    NO_ERROR,
    INPUT_VECTOR_DIMENSION_MISMATCH,
    OUTPUT_VECTOR_DIMENSION_MISMATCH
} MatvecError;

typedef struct {
    const void* impl_ptr;
    idx_t(*nrows_impl)(const void*);
    idx_t(*ncols_impl)(const void*);
    idx_t(*nnz_impl)(const void*);
    fp_t(*get_impl)(const void*, const idx_t, const idx_t);
    fp_t(*compression_ratio_impl)(const void*);
    MatvecError(*matvec_impl)(const void*, const Vector*, Vector*);
    MatvecError(*transpose_matvec_impl)(const void*, const Vector*, Vector*);
} SparseMatrixVTable;

struct SparseMatrixStruct;
typedef struct SparseMatrixStruct SparseMatrix;

struct SparseMatrixStruct {
    SparseMatrixVTable vtable;

    idx_t(*nrows)(const SparseMatrix* self);
    idx_t(*ncols)(const SparseMatrix* self);
    idx_t(*nnz)(const SparseMatrix* self);
    fp_t(*get)(const SparseMatrix* self, const idx_t row, const idx_t col);
    fp_t(*compression_ratio)(const SparseMatrix* self);
    MatvecError(*matvec)(const SparseMatrix* self, const Vector* in, Vector* out);
    MatvecError(*transpose_matvec)(const SparseMatrix* self, const Vector* in, Vector* out);
};

static inline idx_t SparseMatrix_nrows(const SparseMatrix* self) {
    return self->vtable.nrows_impl(self->vtable.impl_ptr);
}

static inline idx_t SparseMatrix_ncols(const SparseMatrix* self) {
    return self->vtable.ncols_impl(self->vtable.impl_ptr);
}

static inline idx_t SparseMatrix_nnz(const SparseMatrix* self) {
    return self->vtable.nnz_impl(self->vtable.impl_ptr);
}

static inline fp_t SparseMatrix_get(const SparseMatrix* self, const idx_t row, const idx_t col) {
    return self->vtable.get_impl(self->vtable.impl_ptr, row, col);
}

static inline fp_t SparseMatrix_compression_ratio(const SparseMatrix* self) {
    return self->vtable.compression_ratio_impl(self->vtable.impl_ptr);
}

static inline MatvecError SparseMatrix_matvec(
    const SparseMatrix* self,
    const Vector* in_vec_ptr,
    Vector* out_vec_ptr
) {
    return self->vtable.matvec_impl(
        self->vtable.impl_ptr,
        in_vec_ptr,
        out_vec_ptr
    );
}

static inline MatvecError SparseMatrix_transpose_matvec(
    const SparseMatrix* self,
    const Vector* in_vec_ptr,
    Vector* out_vec_ptr
) {
    return self->vtable.transpose_matvec_impl(
        self->vtable.impl_ptr,
        in_vec_ptr,
        out_vec_ptr
    );
}

#define INIT_SPARSEMATRIX_INTERFACE { \
    .nrows = SparseMatrix_nrows, \
    .ncols = SparseMatrix_ncols, \
    .nnz = SparseMatrix_nnz, \
    .get = SparseMatrix_get, \
    .compression_ratio = SparseMatrix_compression_ratio, \
    .matvec = SparseMatrix_matvec, \
    .transpose_matvec = SparseMatrix_transpose_matvec, \
}

struct COOMatrixStruct;
typedef struct COOMatrixStruct COOMatrix;

struct COOMatrixStruct {
    idx_t nonzeros;
    idx_t nrows;
    idx_t ncols;

    idx_t* row_idx;
    idx_t* col_idx;
    fp_t* data;

    SparseMatrix(*sparse_matrix)(const COOMatrix* self);
};

extern COOMatrix COOMatrix_init(const idx_t nrows, const idx_t ncols, const idx_t nnz);
extern void COOMatrix_set_row_idx(COOMatrix* mat, const idx_t* row_indices, const idx_t size);
extern void COOMatrix_set_col_idx(COOMatrix* mat, const idx_t* col_indices, const idx_t size);
extern void COOMatrix_set_data(COOMatrix* mat, const fp_t* data, const idx_t size);

// Sorts COOMatrix arrays by row index, in increasing order.
// Column indices are also sorted for equal row index.
extern void COOMatrix_sort_by_row(COOMatrix* mat);

// Sorts COOMatrix arrays by column index, in increasing order.
// Row indices are also sorted for equal column index.
extern void COOMatrix_sort_by_col(COOMatrix* mat);
extern void COOMatrix_free(COOMatrix* mat);

extern SparseMatrix COOMatrix_sparse_matrix(const COOMatrix* self);

struct CSRMatrixStruct;
typedef struct CSRMatrixStruct CSRMatrix;

struct CSRMatrixStruct {
    idx_t nonzeros;
    idx_t nrows;
    idx_t ncols;

    idx_t* row_ptrs;
    idx_t* col_idx;
    fp_t* data;

    SparseMatrix(*sparse_matrix)(const CSRMatrix* self);
};

extern CSRMatrix CSRMatrix_init(const idx_t nrows, const idx_t ncols, const idx_t nnz);
extern void CSRMatrix_set_row_ptrs(CSRMatrix* mat, const idx_t* row_ptrs, const idx_t size);
extern void CSRMatrix_set_col_idx(CSRMatrix* mat, const idx_t* col_indices, const idx_t size);
extern void CSRMatrix_set_data(CSRMatrix* mat, const fp_t* data, const idx_t size);
extern void CSRMatrix_free(CSRMatrix* mat);

extern SparseMatrix CSRMatrix_sparse_matrix(const CSRMatrix* self);

struct CSCMatrixStruct;
typedef struct CSCMatrixStruct CSCMatrix;

struct CSCMatrixStruct {
    idx_t nonzeros;
    idx_t nrows;
    idx_t ncols;

    idx_t* row_idx;
    idx_t* col_ptrs;
    fp_t* data;

    SparseMatrix(*sparse_matrix)(const CSCMatrix* self);
};

extern CSCMatrix CSCMatrix_init(const idx_t nrows, const idx_t ncols, const idx_t nnz);
extern void CSCMatrix_set_row_idx(CSCMatrix* mat, const idx_t* row_indices, const idx_t size);
extern void CSCMatrix_set_col_ptrs(CSCMatrix* mat, const idx_t* col_ptrs, const idx_t size);
extern void CSCMatrix_set_data(CSCMatrix* mat, const fp_t* data, const idx_t size);
extern void CSCMatrix_free(CSCMatrix* mat);

extern SparseMatrix CSCMatrix_sparse_matrix(const CSCMatrix* self);

struct DIAGMatrixStruct;
typedef struct DIAGMatrixStruct DIAGMatrix;

struct DIAGMatrixStruct {
    idx_t ndiags;
    idx_t nrows;
    idx_t ncols;
    idx_t mindim;

    sidx_t* offset;
    fp_t* data;

    SparseMatrix(*sparse_matrix)(const DIAGMatrix* self);
};

extern DIAGMatrix DIAGMatrix_init(const idx_t nrows, const idx_t ncols, const idx_t ndiags);
extern void DIAGMatrix_set_offset(DIAGMatrix* mat, const sidx_t* offset, const idx_t size);
extern void DIAGMatrix_set_data(DIAGMatrix* mat, const fp_t* data, const idx_t size);
extern void DIAGMatrix_free(DIAGMatrix* mat);

extern SparseMatrix DIAGMatrix_sparse_matrix(const DIAGMatrix* self);

struct EIMatrixStruct;
typedef struct EIMatrixStruct EIMatrix;

struct EIMatrixStruct {
    idx_t width;
    idx_t nrows;
    idx_t ncols;

    idx_t* col_idx;
    fp_t* data;

    SparseMatrix(*sparse_matrix)(const EIMatrix* self);
};

extern EIMatrix EIMatrix_init(const idx_t nrows, const idx_t ncols, const idx_t width);
extern void EIMatrix_set_col_idx(EIMatrix* mat, const idx_t* col_indices, const idx_t size);
extern void EIMatrix_set_data(EIMatrix* mat, const fp_t* data, const idx_t size);
extern void EIMatrix_free(EIMatrix* mat);

extern SparseMatrix EIMatrix_sparse_matrix(const EIMatrix* self);

// Converters

// Converts CSRMatrix to COOMatrix (does not free existing CSRMatrix)
extern COOMatrix CSR_to_COO(const CSRMatrix* mat);
// Converts COOMatrix to CSRMatrix (does not free existing COOMatrix)
extern CSRMatrix COO_to_CSR(COOMatrix* mat);
// Converts CSCMatrix to COOMatrix (does not free existing CSCMatrix)
extern COOMatrix CSC_to_COO(const CSCMatrix* mat);
// Converts COOMatrix to CSCMatrix (does not free existing COOMatrix)
extern CSCMatrix COO_to_CSC(COOMatrix* mat);
// Converts CSRMatrix to CSCMatrix (does not free existing CSRMatrix)
extern CSCMatrix CSR_to_CSC(const CSRMatrix* mat);
// Converts CSCMatrix to CSRMatrix (does not free existing CSCMatrix)
extern CSRMatrix CSC_to_CSR(const CSCMatrix* mat);
// Converts DIAGMatrix to COOMatrix (does not free existing DIAGMatrix)
extern COOMatrix DIAG_to_COO(const DIAGMatrix* mat);
// Converts COOMatrix to DIAGMatrix (does not free existing COOMatrix)
extern DIAGMatrix COO_to_DIAG(const COOMatrix* mat);
// Converts DIAGMatrix to CSRMatrix (does not free existing DIAGMatrix)
extern CSRMatrix DIAG_to_CSR(const DIAGMatrix* mat);
// Converts CSRMatrix to DIAGMatrix (does not free existing CSRMatrix)
extern DIAGMatrix CSR_to_DIAG(const CSRMatrix* mat);
// Converts DIAGMatrix to CSCMatrix (does not free existing DIAGMatrix)
extern CSCMatrix DIAG_to_CSC(const DIAGMatrix* mat);
// Converts CSCMatrix to DIAGMatrix (does not free existing CSCMatrix)
extern DIAGMatrix CSC_to_DIAG(const CSCMatrix* mat);
// Converts EIMatrix to COOMatrix (does not free existing EIMatrix)
extern COOMatrix EI_to_COO(const EIMatrix* mat);
// Converts COOMatrix to EIMatrix (does not free existing COOMatrix)
extern EIMatrix COO_to_EI(COOMatrix* mat);
// Converts EIMatrix to CSRMatrix (does not free existing EIMatrix)
extern CSRMatrix EI_to_CSR(const EIMatrix* mat);
// Converts CSRMatrix to EIMatrix (does not free existing CSRMatrix)
extern EIMatrix CSR_to_EI(const CSRMatrix* mat);
// Converts EIMatrix to CSCMatrix (does not free existing EIMatrix)
extern CSCMatrix EI_to_CSC(const EIMatrix* mat);
// Converts CSCMatrix to EIMatrix (does not free existing CSCMatrix)
extern EIMatrix CSC_to_EI(const CSCMatrix* mat);
// Converts EIMatrix to DIAGMatrix (does not free existing EIMatrix)
extern DIAGMatrix EI_to_DIAG(const EIMatrix* mat);
// Converts DIAGMatrix to EIMatrix (does not free existing DIAGMatrix)
extern EIMatrix DIAG_to_EI(const DIAGMatrix* mat);


#endif // SPARSEC_SPARSE_MATRIX_H_
