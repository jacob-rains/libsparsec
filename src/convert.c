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

#include <stdlib.h>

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

// Converts DIAGMatrix to COOMatrix (does not free existing DIAGMatrix)
COOMatrix DIAG_to_COO(const DIAGMatrix* mat) {
    SparseMatrix sp_mat = mat->sparse_matrix(mat);
    COOMatrix result = COOMatrix_init(mat->nrows, mat->ncols, sp_mat.nnz(&sp_mat));
    idx_t coo_idx = 0;
    for (idx_t data_i = 0; data_i < mat->mindim * mat->ndiags; data_i++) {
        if (mat->data[data_i] != 0) {
            const idx_t diag_i = data_i / mat->mindim;
            const sidx_t off_i = mat->offset[diag_i];
            const idx_t diag_ind = data_i % mat->mindim;
            const idx_t row = (idx_t) (-1 * sidx_t_min(0, off_i)) + diag_ind;
            const idx_t col = (idx_t) sidx_t_max(0, off_i) + diag_ind;
            result.row_idx[coo_idx] = row;
            result.col_idx[coo_idx] = col;
            result.data[coo_idx] = mat->data[data_i];
            coo_idx++;
        }
    }
    return result;
}

// Converts COOMatrix to DIAGMatrix (does not free existing COOMatrix)
DIAGMatrix COO_to_DIAG(const COOMatrix* mat) {
    idx_t* diags = (idx_t*) calloc(mat->nrows + mat->ncols - 1, sizeof(idx_t));
    // Scan nonzeros and find diagonals they fall into
    for (idx_t data_i = 0; data_i < mat->nonzeros; data_i++) {
        const fp_t data = mat->data[data_i];
        if (data != 0) {
            const idx_t row_i = mat->row_idx[data_i];
            const idx_t col_i = mat->col_idx[data_i];
            const sidx_t off_i = (sidx_t) col_i - (sidx_t) row_i;
            const idx_t diag_i = (idx_t) ((sidx_t) mat->nrows + off_i - 1);
            diags[diag_i] = 1;
        }
    }
    // Count number of diagonals
    idx_t ndiags = 0;
    for (idx_t diag_i = 0; diag_i < mat->nrows + mat->ncols - 1; diag_i++) {
        ndiags += diags[diag_i];
    }
    DIAGMatrix result = DIAGMatrix_init(mat->nrows, mat->ncols, ndiags);
    // Write offsets
    idx_t off_i = 0;
    for (idx_t diag_i = 0; diag_i < mat->nrows + mat->ncols - 1; diag_i++) {
        if (diags[diag_i]) {
            // Assign offset
            result.offset[off_i] = (sidx_t) diag_i - (sidx_t) mat->nrows + 1;
            // Mark the ordinate of the diagonal (if first diagonal put 0, second put 1, etc.)
            // This way we can find the row of the data array given the offset in the next loop without searching each time.
            diags[diag_i] = off_i;
            off_i++;
        }
    }
    // Write data to diagonals
    for (idx_t data_i = 0; data_i < mat->nonzeros; data_i++) {
        const fp_t data = mat->data[data_i];
        if (data != 0) {
            const idx_t row_i = mat->row_idx[data_i];
            const idx_t col_i = mat->col_idx[data_i];
            const sidx_t off_i = (sidx_t) col_i - (sidx_t) row_i;
            const idx_t diag_i = (idx_t) ((sidx_t) mat->nrows + off_i - 1);
            result.data[diags[diag_i] * result.mindim + idx_t_min(row_i, col_i)] = data;
        }
    }
    free(diags);

    return result;
}

// Converts EIMatrix to COOMatrix (does not free existing EIMatrix)
COOMatrix EI_to_COO(const EIMatrix* mat) {
    SparseMatrix ei_sp_mat = mat->sparse_matrix(mat);
    COOMatrix result = COOMatrix_init(mat->nrows, mat->ncols, ei_sp_mat.nnz(&ei_sp_mat));

    idx_t coo_idx = 0;
    for (idx_t data_i = 0; data_i < mat->nrows * mat->width; data_i++) {
        if (mat->data[data_i] != 0) {
            result.row_idx[coo_idx] = data_i / mat->width;
            result.col_idx[coo_idx] = mat->col_idx[data_i];
            result.data[coo_idx] = mat->data[data_i];
            coo_idx++;
        }
    }

    return result;
}

// Converts COOMatrix to EIMatrix (does not free existing COOMatrix)
EIMatrix COO_to_EI(COOMatrix* mat) {
    // Sort by row to enable computing row width and data placement
    COOMatrix_sort_by_row(mat);
    // Count width of rows
    idx_t current_row = 0;
    idx_t width = 0;
    idx_t current_row_width = 0;
    for (idx_t row_idx_i = 0; row_idx_i < mat->nonzeros; row_idx_i++) {
        if (mat->row_idx[row_idx_i] != current_row) {
            width = idx_t_max(width, current_row_width);
            current_row = mat->row_idx[row_idx_i];
            current_row_width = 1;
        } else {
            current_row_width++;
        }
    }
    // One last time in case longest row is final row
    width = idx_t_max(width, current_row_width);
    EIMatrix result = EIMatrix_init(mat->nrows, mat->ncols, width);
    // Assign data and columns
    idx_t col_ptr = 0;
    current_row = 0;
    for (idx_t data_i = 0; data_i < mat->nonzeros; data_i++) {
        const idx_t row_i = mat->row_idx[data_i];
        const idx_t row_ptr = row_i * width;
        if (row_i != current_row) {
            col_ptr = 0;
            current_row = row_i;
        }
        result.col_idx[row_ptr + col_ptr] = mat->col_idx[data_i];
        result.data[row_ptr + col_ptr] = mat->data[data_i];
        col_ptr++;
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

// Converts DIAGMatrix to CSRMatrix (does not free existing DIAGMatrix)
// TODO: Improve if possible
CSRMatrix DIAG_to_CSR(const DIAGMatrix* mat) {
    COOMatrix intermed = DIAG_to_COO(mat);
    CSRMatrix result = COO_to_CSR(&intermed);
    COOMatrix_free(&intermed);

    return result;
}

// Converts DIAGMatrix to CSCMatrix (does not free existing DIAGMatrix)
// TODO: Improve if possible
CSCMatrix DIAG_to_CSC(const DIAGMatrix* mat) {
    COOMatrix intermed = DIAG_to_COO(mat);
    CSCMatrix result = COO_to_CSC(&intermed);
    COOMatrix_free(&intermed);

    return result;
}

// Converts CSRMatrix to DIAGMatrix (does not free existing CSRMatrix)
// TODO: Improve if possible
DIAGMatrix CSR_to_DIAG(const CSRMatrix* mat) {
    COOMatrix intermed = CSR_to_COO(mat);
    DIAGMatrix result = COO_to_DIAG(&intermed);
    COOMatrix_free(&intermed);

    return result;
}

// Converts CSCMatrix to DIAGMatrix (does not free existing CSCMatrix)
// TODO: Improve if possible
DIAGMatrix CSC_to_DIAG(const CSCMatrix* mat) {
    COOMatrix intermed = CSC_to_COO(mat);
    DIAGMatrix result = COO_to_DIAG(&intermed);
    COOMatrix_free(&intermed);

    return result;
}

// Converts EIMatrix to CSRMatrix (does not free existing EIMatrix)
// TODO: Improve if possible
CSRMatrix EI_to_CSR(const EIMatrix* mat) {
    COOMatrix intermed = EI_to_COO(mat);
    CSRMatrix result = COO_to_CSR(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
// Converts CSRMatrix to EIMatrix (does not free existing CSRMatrix)
// TODO: Improve if possible
EIMatrix CSR_to_EI(const CSRMatrix* mat) {
    COOMatrix intermed = CSR_to_COO(mat);
    EIMatrix result = COO_to_EI(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
// Converts EIMatrix to CSCMatrix (does not free existing EIMatrix)
// TODO: Improve if possible
CSCMatrix EI_to_CSC(const EIMatrix* mat) {
    COOMatrix intermed = EI_to_COO(mat);
    CSCMatrix result = COO_to_CSC(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
// Converts CSCMatrix to EIMatrix (does not free existing CSCMatrix)
// TODO: Improve if possible
EIMatrix CSC_to_EI(const CSCMatrix* mat) {
    COOMatrix intermed = CSC_to_COO(mat);
    EIMatrix result = COO_to_EI(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
// Converts EIMatrix to DIAGMatrix (does not free existing EIMatrix)
// TODO: Improve if possible
DIAGMatrix EI_to_DIAG(const EIMatrix* mat) {
    COOMatrix intermed = EI_to_COO(mat);
    DIAGMatrix result = COO_to_DIAG(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
// Converts DIAGMatrix to EIMatrix (does not free existing DIAGMatrix)
// TODO: Improve if possible
EIMatrix DIAG_to_EI(const DIAGMatrix* mat) {
    COOMatrix intermed = DIAG_to_COO(mat);
    EIMatrix result = COO_to_EI(&intermed);
    COOMatrix_free(&intermed);

    return result;
}
