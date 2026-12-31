// test.c: Source file defining unit and ensemble tests for the library.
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
#include "test_common.h"

#include "test_bicg.c"
#include "test_convert.c"
#include "test_coomatrix.c"
#include "test_cscmatrix.c"
#include "test_csrmatrix.c"
#include "test_diagmatrix.c"
#include "test_eimatrix.c"
#include "test_jacobipreconditioner.c"
#include "test_pbicgstab.c"
#include "test_pcg.c"
#include "test_vector.c"

typedef TestResult(*test_fn)(void);

int main() {
    test_fn tests[] = {
        // test_vector_print,
        test_vector_dot,
        test_vector_norm,
        test_vector_scale,
        test_vector_normalize,
        test_vector_set_zero,
        test_vector_axby,
        test_csrmatrix_compression_ratio,
        test_cscmatrix_compression_ratio,
        test_coomatrix_compression_ratio,
        test_diagmatrix_compression_ratio,
        test_eimatrix_compression_ratio,
        test_csrmatrix_get,
        test_cscmatrix_get,
        test_coomatrix_get,
        test_diagmatrix_get,
        test_eimatrix_get,
        test_csr_to_coo,
        test_csr_to_csc,
        test_csr_to_diag,
        test_csr_to_ei,
        test_csc_to_coo,
        test_csc_to_csr,
        test_csc_to_diag,
        test_csc_to_ei,
        test_coo_to_csc,
        test_coo_to_csr,
        test_coo_to_diag,
        test_coo_to_ei,
        test_diag_to_coo,
        test_diag_to_csc,
        test_diag_to_csr,
        test_diag_to_ei,
        test_ei_to_coo,
        test_ei_to_csc,
        test_ei_to_csr,
        test_ei_to_diag,
        test_coo_sort_row,
        test_coo_sort_col,
        test_jacobi_preconditioner,
        test_coomatrix_meta,
        test_coomatrix_interface,
        test_coomatrix_matvecs,
        test_csrmatrix_matvecs,
        test_cscmatrix_matvecs,
        test_diagmatrix_matvecs,
        test_eimatrix_matvecs,
        test_cg_step,
        test_cg,
        test_pcg_step,
        test_pcg,
        test_bicg_step,
        test_bicg,
        test_bicgstab_step,
        test_bicgstab,
        test_pbicgstab_step,
        test_pbicgstab,
    };

    size_t num_errors = 0;
    size_t num_tests = sizeof(tests) / sizeof(test_fn);

    for (size_t test_i = 0; test_i < num_tests; test_i++) {
        num_errors += tests[test_i]();
    }

    printf(ANSI_COLOR_GREEN "\n%zu passed.\n" ANSI_COLOR_RESET, num_tests - num_errors);
    printf((num_errors) ? ANSI_COLOR_RED "%zu errors.\n" ANSI_COLOR_RESET
                        : ANSI_COLOR_GREEN "%zu errors.\n" ANSI_COLOR_RESET, num_errors);

    return 0;
}
