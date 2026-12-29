# LIBSPARSEC
A small sparse matrix solver library written in C.

## Features
- Modular, plugin-like interface for different sparse matrix representations
    - Currently implemented matrix representations:
        - Sparse COOrdinate (COOMatrix)
        - Compressed Sparse Row (CSRMatrix)
        - Compressed Sparse Column (CSCMatrix)
        - Matrix Diagonal (DIAGMatrix)
        - Ellpack-Itpack (EIMatrix)
- Modular solver interface for symmetric and asymmetric matrices
    - Currently implemented solvers:
        - Preconditioned Biconjugate Gradient Stabilized (PBiCGStab)
        - Preconditioned Conjugate Gradient (PCG)
        - Biconjugate Gradient (BiCG)
    - Planned solvers:
        - Preconditioned Conjugate Gradient Normal Equations (CGNE)
        - Generalized Minimum Residual Method (GMRES)
        - Arnoldi Eigenvalue solver
- Modular preconditioner interface
    - Currently implemented preconditioners:
        - Jacobi Preconditioner
    - Planned preconditioners:
        - Gauss-Seidel Preconditioner
        - Incomplute LU Factorization (ILU) Preconditioner
            - ILU(0) & ILU(p)
        - Diagonal ILU Preconditioner (DILU)

## Dependencies
libsparsec has no external dependencies beyond libc.
[bear](https://github.com/rizsotto/Bear) is required to generate compile_commands.json, and memory leak checks require [valgrind](https://valgrind.org/), but neither are necessary to compile the library.

## Compiling
The library can be compiled by running
```bash
make
```
The tests can be run with
```bash
make test
```
To create a compile_commands.json file for clangd, first make sure [bear](https://github.com/rizsotto/Bear) is installed and then run
```bash
make all
```
or
```bash
make compile_commands.json
```
To test for memory leaks, make sure [valgrind](https://valgrind.org/) is installed and run
```bash
make valgrind
```

## Using libsparsec
To compile your program with libsparsec, include "sparsec.h" and make sure to include the gcc flags:
```bash
-I<path/to/inc> -L<path/to/lib> -lsparsec
```
for example:
```bash
gcc <your-program.c> -o out -Isparsec/inc -Lsparsec/lib -lsparsec
```

## License
libsparsec is free software and is licensed under the [GNU AGPLv3](LICENSE.txt)
