#include <string.h>
#include <math.h>

internal void
MatInit(matrix* C)
{
	if (C->Data != nullptr) { free(C->Data); }
	C->Data = (F64*)malloc(sizeof(F64)*C->NRows*C->NCols);
	AssertAlways(C->Data != nullptr);
}

internal void
MatZero(matrix* A)
{
	memset(A, 0, sizeof(F64)*A->NRows*A->NCols);
}

internal void
_MatMul_mm(matrix* C, const matrix* A, const matrix* B)
{
	for (U64 i = 0; i < C->NRows; ++i) {
		for (U64 k = 0; k < A->NCols; ++k) {
			for (U64 j = 0; j < C->NCols; ++j) {
				mat_at(C, i, j) += mat_at(A, i, k) * mat_at(B, k, j);
			}
		}
	}
}

internal void
_MatMul_mt(matrix* C, const matrix* A, const matrix* B)
{
	for (U64 i = 0; i < C->NRows; ++i) {
		for (U64 k = 0; k < A->NCols; ++k) {
			for (U64 j = 0; j < C->NCols; ++j) {
				mat_at(C, i, j) += mat_at(A, i, k) * mat_at(B, k, j);
			}
		}
	}
}

internal void
_MatMul_tm(matrix* C, const matrix* A, const matrix* B)
{
	for (U64 i = 0; i < C->NRows; ++i) {
		for (U64 k = 0; k < A->NCols; ++k) {
			for (U64 j = 0; j < C->NCols; ++j) {
				mat_at(C, i, j) += mat_at(A, i, k) * mat_at(B, k, j);
			}
		}
	}
}

internal void
_MatMul_tt(matrix* C, const matrix* A, const matrix* B)
{
	for (U64 i = 0; i < C->NRows; ++i) {
		for (U64 k = 0; k < A->NCols; ++k) {
			for (U64 j = 0; j < C->NCols; ++j) {
				mat_at(C, i, j) += mat_at(A, i, k) * mat_at(B, k, j);
			}
		}
	}
}

internal void
MatMul(matrix* C, const matrix* A, const matrix* B, I32 At, I32 Bt)
{
	U64 ARows = (At) ? A->NCols : A->NRows;
	U64 ACols = (At) ? A->NRows : A->NCols;
	U64 BRows = (Bt) ? B->NCols : B->NRows;
	U64 BCols = (Bt) ? B->NRows : B->NCols;

	AssertAlways(ARows == C->NRows && BCols == C->NCols && ACols == BRows);
	
	MatZero(C);
	switch ((At<<1)|Bt)
	{
		case 0b00: { _MatMul_mm(C, A, B); }
		case 0b01: { _MatMul_mt(C, A, B); }
		case 0b10: { _MatMul_tm(C, A, B); }
		case 0b11: { _MatMul_tt(C, A, B); }
	}
}

internal F64
Dot(const vector* X, const vector* Y)
{
	AssertAlways(X->N == Y->N);
	F64 Result = 0;
	for (U64 i = 0; i < X->N; ++i) {
		Result += vec_at(X, i) * vec_at(Y, i);
	}
	return Result;
}
