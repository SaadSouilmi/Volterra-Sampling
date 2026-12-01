#include <string.h>
#include <math.h>

internal void
MatInit(matrix* C)
{
	if (C->Data != nullptr) { free(C->Data); }
	C->Data = (F64*)calloc(C->NRows*C->NCols, sizeof(F64));
	AssertAlways(C->Data != nullptr);
}

internal void
MatZero(matrix* A)
{
	memset(A->Data, 0, sizeof(F64)*A->NRows*A->NCols);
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

internal void
VecInit(vector* X)
{
	if (X->Data != nullptr) { free(X->Data); }
	X->Data = (F64*)calloc(X->N, sizeof(F64));
	AssertAlways(X->Data != nullptr);
}

internal void
VecZero(vector* X)
{
	memset(X->Data, 0, sizeof(F64)*X->N);
}

internal void
VecFill(vector* X, F64 x)
{
	for (U64 i = 0; i < X->N; ++i) {
		vec_at(X, i) = x;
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

internal void 
MatVecMul(vector* Y, const matrix* A, const vector* X)
{
	AssertAlways(A->NRows == Y->N && A->NCols == X->N);

	VecZero(Y);
	for (U64 i = 0; i < Y->N; ++i) {
		for (U64 j = 0; j < X->N; ++j) {
			vec_at(Y, i) += mat_at(A, i, j) * vec_at(X, j);
		}
	}
}

/*
* LDL decomposition of covariance matrix C \in R^{nxn}
* First convert it to correlation matrix with 1.0 diagonals
* Than compute LDL for Corr so Corr = LDL^T = BB^T
* With S = Sqrt(Diag(C)), than C = SB(SB)^T
* Return SB \in R^{nxr} that way for Z ~ N(0, I_r), SBZ \sim N(0, C)
* or I guess \approx C since we retain only r components
*/
internal void 
LDLDecomp(matrix* B, const matrix* C, U64 r)
{
	AssertAlways(C->NRows == C->NCols);
	U64 NRows = C->NRows;
	r = Min(r, NRows);

	// Computing the correlation matrix
	vector S{ .N=NRows }; VecInit(&S);
	for (U64 i = 0; i < NRows; ++i) {
		AssertAlways(mat_at(C, i, i) > 0.0);
		vec_at(&S, i) = sqrt(mat_at(C, i, i));
	}

	matrix Corr{ .NRows=NRows, .NCols=NRows }; MatInit(&Corr);
	for (U64 i = 0; i < NRows; ++i) {
		for (U64 j = 0; j < NRows; ++j) {
			if (i == j) { mat_at(&Corr, i, j) = 1.0; continue; }
			mat_at(&Corr, i, j) = mat_at(C, i, j) / (vec_at(&S, i) * vec_at(&S, j));
		}
	}

	// Computing the LDL of Corr
	matrix L{ .NRows=NRows, .NCols=r }; MatInit(&L);
	vector D{ .N=r }; VecInit(&D);
	vector V{ .N=NRows }; VecInit(&V); VecFill(&V, 1.0);
	I32 *Used = (I32*)calloc(NRows, sizeof(I32));
	AssertAlways(Used != nullptr);
	for (U64 k = 0; k < r; ++k) {
		// Select largest pivot
		U64 p = NRows;
		for (U64 j = 0; j < NRows; ++j) {
			if (!Used[j] && (p == NRows || vec_at(&V, j) > vec_at(&V, p))) {
				p = j;
			}
		}
		Used[p] = 1;
		F64 Pivot = vec_at(&V, p);
		vec_at(&D, k) = Pivot;
		mat_at(&L, p, k) = 1.0;
		for (U64 j = 0; j < NRows; ++j) {
			if (Used[j]) { continue; }
			F64 Cov = mat_at(&Corr, j, p);
			for (U64 m = 0; m < k; ++m) {
				Cov -= mat_at(&L, j, m) * vec_at(&D, m) * mat_at(&L, p, m);
			}
			F64 Ljk = Cov / Pivot;
			mat_at(&L, j, k) = Ljk;
			vec_at(&V, j) -= Ljk * Ljk * Pivot;
		}
	}
	free(Used);

	// Computing the output matrix
	B->NRows = NRows; B->NCols = r; MatInit(B);
	for (U64 k = 0; k < r; ++k) {
		F64 Scale = sqrt(vec_at(&D, k));
		for (U64 j = 0; j < NRows; ++j) {
			mat_at(B, j, k) = vec_at(&S, j) * mat_at(&L, j, k) * Scale;
		}
	}
}

