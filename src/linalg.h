#ifndef LINALG_H
#define LINALG_H

#include <stdlib.h>

struct matrix {
	F64* Data = nullptr;
	U64 NRows = 0, NCols = 0;

	~matrix() { free(Data); }
};
#define mat_at(A, i, j) ((A)->Data[(U64)(i)*(A)->NCols + (j)])

struct vector { 
	F64 *Data = nullptr; U64 N = 0;
	
	~vector() { free(Data); }
};
#define vec_at(V, i) ((V)->Data[(U64)(i)])

internal void MatInit(matrix* C);
internal void MatZero(matrix* A); 
internal void MatMul(matrix* C, const matrix* A, const matrix* B);

internal void VecInit(vector* X);
internal void VecZero(vector* X);
internal void VecFill(vector* X, F64 x);
internal F64 Dot(const vector* X, const vector* Y);
internal void MatVecMul(vector* Y, const matrix* A, const vector* X);

internal void LDLDecomp(matrix* B, const matrix* C, U64 r);


#endif // LINALG_H
