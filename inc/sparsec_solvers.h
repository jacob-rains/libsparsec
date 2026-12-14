// sparsec_solvers.h: Header file defining Solver interface and implementations.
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
#ifndef SPARSEC_SOLVERS_H_
#define SPARSEC_SOLVERS_H_

#include <stdbool.h>
#include "sparsec_preconditioners.h"
#include "sparsec_sparsematrix.h"

typedef struct {
    bool converged;
    size_t iterations;
    fp_t residual_norm;
} SolverResult;

typedef struct {
    void* impl_ptr;
    SolverResult(*solve_impl)(void*, const SparseMatrix*, const Vector*, Vector*);
} SolverVTable;

struct SolverStruct;
typedef struct SolverStruct Solver;

struct SolverStruct {
    SolverVTable vtable;

    SolverResult(*solve)(Solver* self, const SparseMatrix* mat, const Vector* rhs, Vector* soln);
};

static inline SolverResult Solver_solve(Solver* self, const SparseMatrix* mat, const Vector* rhs, Vector* soln) {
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
} PCGOptions;

#define PCG_OPTIONS_DEFAULT { \
    .abs_tol = 1e-10, \
    .rel_tol = 1e-5, \
    .max_iter = 100, \
    .preconditioner = NULL, \
}

struct PCGStruct;
typedef struct PCGStruct PCG;

struct PCGStruct {
    PCGOptions options;

    Solver(*solver)(PCG* self);
};

extern PCG PCG_init(const PCGOptions options);

extern Solver PCG_solver(PCG* self);

typedef struct {
    fp_t abs_tol;
    fp_t rel_tol;
    size_t max_iter;
    Preconditioner* preconditioner;
} BiCGOptions;

#define BICG_OPTIONS_DEFAULT { \
    .abs_tol = 1e-10, \
    .rel_tol = 1e-5, \
    .max_iter = 100, \
    .preconditioner = NULL, \
}

struct BiCGStruct;
typedef struct BiCGStruct BiCG;

struct BiCGStruct {
    BiCGOptions options;

    Solver(*solver)(BiCG* self);
};

extern BiCG BiCG_init(const BiCGOptions options);

extern Solver BiCG_solver(BiCG* self);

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

struct PBiCGStabStruct;
typedef struct PBiCGStabStruct PBiCGStab;

struct PBiCGStabStruct {
    PBiCGStabOptions options;

    Solver(*solver)(PBiCGStab* self);
};

extern PBiCGStab PBiCGStab_init(const PBiCGStabOptions options);

extern Solver PBiCGStab_solver(PBiCGStab* self);

#endif // SPARSEC_SOLVERS_H_
