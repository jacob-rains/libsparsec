// vector.c: Source file implementing the Vector math methods used throughout
// the library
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

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

Vector Vector_empty(const idx_t size) {
    Vector result = {
        .length = size,
        .array = (fp_t*) malloc(size * sizeof(fp_t)),
    };
    return result;
}

Vector Vector_zeros(const idx_t size) {
    Vector result = {
        .length = size,
        .array = (fp_t*) calloc(size, sizeof(fp_t)),
    };
    return result;
}

Vector Vector_rand_uniform(const idx_t size) {
    Vector result = {
        .length = size,
        .array = (fp_t*) malloc(size * sizeof(fp_t)),
    };

    for (idx_t i = 0; i < size; i++) {
        result.array[i] = (fp_t) rand() / RAND_MAX;
    }

    return result;
}

// Uses Box-Muller method
static inline fp_t randn() {
    // Make sure u != 0
    const fp_t u = (fp_t) (rand() % RAND_MAX + 1) / RAND_MAX;
    const fp_t v = (fp_t) rand() / RAND_MAX;
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}

typedef struct {
    const fp_t x;
    const fp_t y;
} Fp_tPair;

// Returns both variates of Box-Muller method (more efficient when two are needed)
static inline Fp_tPair randn_2() {
    // Make sure u != 0
    const fp_t u = (fp_t) (rand() % RAND_MAX + 1) / RAND_MAX;
    const fp_t v = (fp_t) rand() / RAND_MAX;
    const fp_t amp = sqrt(-2 * log(u));
    const fp_t ang = 2 * M_PI * v;
    const Fp_tPair pair = { .x = amp * cos(ang), .y = amp * sin(ang) };
    return pair;
}

Vector Vector_rand_normal(
    const idx_t size,
    const fp_t mean,
    const fp_t std
) {
    Vector result = {
        .length = size,
        .array = (fp_t*) malloc(size * sizeof(fp_t)),
    };

    for (idx_t i = 0; i < size - 1; i += 2) {
        Fp_tPair randn_pair = randn_2();
        result.array[i] = randn_pair.x * std + mean;
        result.array[i + 1] = randn_pair.y * std + mean;
    }
    if (size % 2 == 1) {
        result.array[size - 1] = randn() * std + mean;
    }

    return result;
}

void Vector_set_zero(Vector* vector) {
    // We can use memset here even though fp_t is floating point
    // because the byte 0 corresponds to 0 in floating point anyway
    memset(vector->array, 0, vector->length * sizeof(fp_t));
}

// Size is here for size checking purposes
void Vector_copy_array(Vector* dest, const fp_t* source, const idx_t size) {
    if (dest->length != size) {
        fprintf(
            stderr,
            __FILE__ "/Vector_copy_array: Dimension mismatch (%zu != %zu)\n",
            dest->length,
            size
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(dest->array, source, size * sizeof(fp_t));
}

void Vector_copy_Vector(Vector* dest, const Vector* source) {
    if (dest->length != source->length) {
        fprintf(
            stderr,
            __FILE__ "/Vector_copy_Vector: Dimension mismatch (%zu != %zu)\n",
            dest->length,
            source->length
        );
        fflush(stderr);
        exit(1);
    }
    memcpy(dest->array, source->array, dest->length * sizeof(fp_t));
}

void Vector_free(Vector* vector) {
    if (vector->array != NULL) {
        free(vector->array);
        vector->array = NULL;
    }
}

void Vector_print(const Vector* vector) {
    printf("< ");
    for (idx_t idx = 0; idx < vector->length - 1; idx++) {
        printf("%f, ", vector->array[idx]);
    }
    printf("%f >\n", vector->array[vector->length - 1]);
}

fp_t Vector_dot(const Vector* vector_1, const Vector* vector_2) {
    if (vector_1->length != vector_2->length) {
        fprintf(
            stderr,
            __FILE__ "/Vector_dot: Dimension mismatch (%zu != %zu)\n",
            vector_1->length,
            vector_2->length
        );
        fflush(stderr);
        exit(1);
    }
    fp_t result = 0;
    for (idx_t i = 0; i < vector_1->length; i++) {
        result += vector_1->array[i] * vector_2->array[i];
    }
    return result;
}

fp_t Vector_norm(const Vector* vector) {
    return sqrt(fabs(Vector_dot(vector, vector)));
}

void Vector_scale(Vector* vector, const fp_t scalar) {
    for (idx_t i = 0; i < vector->length; i++) {
        vector->array[i] *= scalar;
    }
}

void Vector_normalize(Vector* vector) {
    const fp_t norm = Vector_norm(vector);
    Vector_scale(vector, 1.0 / norm);
}

// Computes a * x + b * y, where a & b are scalars and x & y are vectors
void Vector_axby(
    const fp_t a,
    const Vector* x,
    const fp_t b,
    const Vector* y,
    Vector* result
) {
    if (x->length != y->length) {
        fprintf(
            stderr,
            __FILE__ "/Vector_axby: x-y Dimension mismatch (%zu != %zu)\n",
            x->length,
            y->length
        );
        fflush(stderr);
        exit(1);
    }
    if (x->length != result->length) {
        fprintf(
            stderr,
            __FILE__ "/Vector_axby: Result vector wrong size for inputs (%zu != %zu)",
            x->length,
            result->length
        );
        fflush(stderr);
        exit(1);
    }
    for (idx_t i = 0; i < x->length; i++) {
        result->array[i] = a * x->array[i] + b * y->array[i];
    }
}
