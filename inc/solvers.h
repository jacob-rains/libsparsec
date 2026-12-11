// solvers.h: Header file defining Solver interface and implementations.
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
#ifndef SOLVERS_H_
#define SOLVERS_H_

#include <stdbool.h>
#include "preconditioners.h"
#include "sparsematrix.h"

typedef struct {
    bool converged;
    size_t iterations;
    fp_t residual_norm;
} SolverResult;

typedef struct {
    void* impl_ptr;
    SolverResult(*solve_impl)(void*, const SparseMatrix*, const Vector*, Vector*);
} SolverVTable;

typedef struct {
    SolverVTable vtable;

    SolverResult(*solve)(void*, const SparseMatrix*, const Vector*, Vector*);
} Solver;

static inline SolverResult Solver_solve(void* ptr, const SparseMatrix* mat, const Vector* rhs, Vector* soln) {
    Solver* self = (Solver*) ptr;
    return self->vtable.solve_impl(self->vtable.impl_ptr, mat, rhs, soln);
}

#define INIT_SOLVER_INTERFACE { \
    .solve = Solver_solve, \
}

typedef struct {
    fp_t abs_tol;
    fp_t rel_tol;
    size_t max_iter;
    Preconditioner* preconditioner;
} PBiCGStabOptions;

#define PBICGSTAB_OPTIONS_DEFAULT { \
    .abs_tol = 1e-10, \
    .rel_tol = 1e-5, \
    .max_iter = 100, \
    .preconditioner = NULL, \
}

typedef struct {
    PBiCGStabOptions options;

    Solver(*solver)(void*);
} PBiCGStab;

extern PBiCGStab PBiCGStab_init(const PBiCGStabOptions);

extern Solver PBiCGStab_solver(void*);

#endif // SOLVERS_H_
