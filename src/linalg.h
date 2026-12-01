#ifndef LINALG_H
#define LINALG_H

struct matrix {
	F64* Data = nullptr;
	U64 NRows, NCols;
};
#define mat_at(A, i, j) ((A)->Data[(U64)(i)*(A)->NCols + (j)])

struct vector { F64 *Data; U64 N; };
#define vec_at(V, i) ((V)->Data[(U64)(i)])

internal void MatInit(matrix* C);
internal void MatZero(matrix* A); 
internal void MatMul(matrix* C, const matrix* A, const matrix* B);
internal F64 Dot(const vector* X, const vector* Y);


#endif // LINALG_H
