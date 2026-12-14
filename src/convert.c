// convert.c: Source file implementing the sparse matrix representation converters.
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

// Converts CSRMatrix to COOMatrix (does not free existing CSRMatrix)
COOMatrix CSR_to_COO(const CSRMatrix* mat) {
    COOMatrix result = COOMatrix_init(mat->nrows, mat->ncols, mat->nonzeros);
    idx_t index = 0;
    for (idx_t row_i = 0; row_i < mat->nrows; row_i++) {
        for (idx_t col_j = mat->row_ptrs[row_i]; col_j < mat->row_ptrs[row_i + 1]; col_j++) {
            result.row_idx[index] = row_i;
            result.col_idx[index] = mat->col_idx[col_j];
            result.data[index] = mat->data[index];
            index++;
        }
    }

    return result;
}

// Converts COOMatrix to CSRMatrix (does not free existing COOMatrix)
CSRMatrix COO_to_CSR(COOMatrix* mat) {
    COOMatrix_sort_by_row(mat);
    CSRMatrix result = CSRMatrix_init(mat->nrows, mat->ncols, mat->nonzeros);
    idx_t current_row = 0;
    for (idx_t idx = 0; idx < mat->nonzeros; idx++) {
        result.data[idx] = mat->data[idx];
        result.col_idx[idx] = mat->col_idx[idx];
        if (mat->row_idx[idx] > current_row) {
            for (idx_t i = current_row + 1; i <= mat->row_idx[idx]; i++) {
                result.row_ptrs[i] = idx;
            }
            current_row = mat->row_idx[idx];
        }
    }
    for (idx_t i = current_row + 1; i < mat->nrows + 1; i++) {
        result.row_ptrs[i] = mat->nonzeros;
    }

    return result;
}

// Converts CSCMatrix to COOMatrix (does not free existing CSCMatrix)
COOMatrix CSC_to_COO(const CSCMatrix* mat) {
    COOMatrix result = COOMatrix_init(mat->nrows, mat->ncols, mat->nonzeros);
    idx_t index = 0;
    for (idx_t col_i = 0; col_i < mat->ncols; col_i++) {
        for (idx_t row_j = mat->col_ptrs[col_i]; row_j < mat->col_ptrs[col_i + 1]; row_j++) {
            result.row_idx[index] = mat->row_idx[row_j];
            result.col_idx[index] = col_i;
            result.data[index] = mat->data[index];
            index++;
        }
    }

    return result;
}

// Converts COOMatrix to CSCMatrix (does not free existing COOMatrix)
CSCMatrix COO_to_CSC(COOMatrix* mat) {
    COOMatrix_sort_by_col(mat);
    CSCMatrix result = CSCMatrix_init(mat->nrows, mat->ncols, mat->nonzeros);
    idx_t current_col = 0;
    for (idx_t idx = 0; idx < mat->nonzeros; idx++) {
        result.data[idx] = mat->data[idx];
        result.row_idx[idx] = mat->row_idx[idx];
        if (mat->col_idx[idx] > current_col) {
            for (idx_t i = current_col + 1; i <= mat->col_idx[idx]; i++) {
                result.col_ptrs[i] = idx;
            }
            current_col = mat->col_idx[idx];
        }
    }
    for (idx_t i = current_col + 1; i < mat->ncols + 1; i++) {
        result.col_ptrs[i] = mat->nonzeros;
    }

    return result;
}

// Converts CSRMatrix to CSCMatrix (does not free existing CSRMatrix)
// TODO: Improve if possible
CSCMatrix CSR_to_CSC(const CSRMatrix* mat) {
    COOMatrix intermed = CSR_to_COO(mat);
    CSCMatrix result = COO_to_CSC(&intermed);
    COOMatrix_free(&intermed);

    return result;
}

// Converts CSCMatrix to CSRMatrix (does not free existing CSCMatrix)
// TODO: Improve if possible
CSRMatrix CSC_to_CSR(const CSCMatrix* mat) {
    COOMatrix intermed = CSC_to_COO(mat);
    CSRMatrix result = COO_to_CSR(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
