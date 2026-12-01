#include <math.h>

internal model_params 
MakeParams(F64 Alpha, F64 Lambda, F64 Theta, F64 Kappa0, F64 Kappa2)
{
	AssertAlways(Alpha > 0.5 && Alpha < 1);
	AssertAlways(Lambda > 0);
	AssertAlways(Kappa0 > 0);
	AssertAlways(Kappa2 >= 0);

	MLQuad QR, Qf;
	MLQuadInit(Alpha, 1, &QR);
	MLQuadInit(Alpha, Alpha, &Qf);
	return {Alpha, Lambda, Theta, Kappa0, Kappa2, QR, Qf};
}

internal inline F64 
R(F64 t, model_params* P)
{
	return MLQuadEval(P->Lambda * pow(t, P->Alpha), &P->QR);
}

internal inline F64 
f(F64 t, model_params* P)
{
	F64 X = pow(t, P->Alpha-1);
	return P->Lambda * X * MLQuadEval(P->Lambda * X * t, &P->Qf);
}

internal inline F64
g(F64 t, F64 X0, model_params* P)
{
	return P->Theta + (X0 - P->Theta)*R(t, P);
}

internal void GaussJacobi(F64 Dt, model_params *P, F64 *GJNodes, F64 *GJWeights);

internal void
MakeCorrMatrix(matrix* C, U64 NSteps, F64 Dt, model_params* P)
{
	C->NRows = NSteps+1;
	C->NCols = NSteps+1;
	MatInit(C);

	// First row 
	mat_at(C, 0, 0) = Dt;
	F64 X = 0;
	F64 RPrev = 1.0;
	F64 RCurr = 0;
	for (U64 j = 1; j <= NSteps; ++j) {
		X += Dt;
		RCurr = R(X, P);
		mat_at(C, 0, j) = RPrev - RCurr;
		mat_at(C, j, 0) = mat_at(C, 0, j);
		RPrev = RCurr;
	}

	/*
	* For C_{i, j} i,j >= 2 we use Gauss Legendre quadrature
	* Precompute f in the nodes so f(Dt * (k + GLNodes[q])), k = 1,...,NSteps-1
	* F[N_GL*k + q] = f(Dt * (k + GLNodes[q]))
	*/
	F64 *F = (F64*)malloc(sizeof(F64)*N_GL*(NSteps-1));
	AssertAlways(F != nullptr);
	for (U64 k = 0; k < NSteps-1; ++k) {
		for (U64 q = 0; q < N_GL; ++q) {
			F[N_GL*k + q] = f(Dt * (k + 1 + GLNodes[q]), P);
		}
	}
	
	for (U64 i = 2; i <= NSteps; ++i) {
		F64 *Fi = F + (i-2)*N_GL;
		for (U64 j = i; j <= NSteps; ++j) {
			F64 *Fj = F + (j-2)*N_GL;
			F64 Sum = 0;
			for (U64 q = 0; q < N_GL; ++q) {
				Sum += GLWeights[q] * Fi[q] * Fj[q];
			}
			mat_at(C, i, j) = Dt * Sum;
			mat_at(C, j, i) = mat_at(C, i, j);
		}
	}

	free(F);

	// U = V^Alpha absorbs the singular power in C[1,j] for j >= 2.
	F64 Alpha = P->Alpha;
	F64 ArgScale = P->Lambda * pow(Dt, Alpha);
	F64 InvAlpha = 1.0 / Alpha;
	F64 LagNodes[N_GL], Weights[N_GL];
	for (U64 q = 0; q < N_GL; ++q) {
		F64 U = GLNodes[q];
		LagNodes[q] = pow(U, InvAlpha);
		Weights[q] = GLWeights[q] * ArgScale * InvAlpha * MLQuadEval(ArgScale * U, &P->Qf);
	}

	for (U64 j = 2; j <= NSteps; ++j) {
		F64 Sum = 0;
		for (U64 q = 0; q < N_GL; ++q) {
			Sum += Weights[q] * f(Dt * (j - 1 + LagNodes[q]), P);
		}
		mat_at(C, 1, j) = Sum;
		mat_at(C, j, 1) = Sum;
	}

	// Both kernel factors are singular in C[1,1].
	F64 GJNodes[N_GJ], GJWeights[N_GJ];
	GaussJacobi(Dt, P, GJNodes, GJWeights);
	F64 Power = Alpha / (2.0*Alpha - 1.0);
	F64 KernelScale = ArgScale / Dt;

	F64 C11 = 0;
	for (U64 q = 0; q < N_GJ; ++q) {
		F64 V = GJNodes[q];
		F64 Reg = KernelScale * MLQuadEval(ArgScale * pow(V, Alpha), &P->Qf);
		F64 RegShifted = KernelScale * MLQuadEval(ArgScale * pow(V, Alpha*Power), &P->Qf);

		C11 += GJWeights[q] * Power * RegShifted * RegShifted / Reg;
	}
	mat_at(C, 1, 1) = C11;
}


internal F64
JacobiP(I32 N, F64 A, F64 B, F64 X)
{
	if (N == 0) { return 1.0; }

	F64 Prev = 1.0;
	F64 Curr = 0.5 * ((A + B + 2.0) * X + A - B);

	for (I32 K = 1; K < N; ++K)
	{
		F64 S = 2.0*K + A + B;

		F64 CurrCoeff = (S + 1.0) * (S*(S + 2.0)*X + (A - B)*(A + B));
		F64 PrevCoeff = 2.0 * (K + A) * (K + B) * (S + 2.0);
		F64 Denom = 2.0 * (K + 1.0) * (K + A + B + 1.0) * S;

		F64 Next = (CurrCoeff*Curr - PrevCoeff*Prev) / Denom;
		Prev = Curr;
		Curr = Next;
	}

	return Curr;
}

internal void
GaussJacobi(F64 Dt, model_params *P, F64 *GJNodes, F64 *GJWeights)
{
	AssertAlways(Dt > 0.0);

	F64 B = P->Alpha - 1.0;
	F64 DerivScale = 0.5 * (N_GJ + P->Alpha);

	for (I32 J = 0; J < N_GJ; ++J)
	{
		F64 X = cos(PI * (J + 0.5) / N_GJ);

		for (I32 Iter = 0; ; ++Iter)
		{
			AssertAlways(Iter < 100);

			F64 Value = JacobiP(N_GJ, 0.0, B, X);
			F64 DP = DerivScale * JacobiP(N_GJ - 1, 1.0, P->Alpha, X);
			F64 Step = Value / DP;

			X -= Step;
			if (fabs(Step) <= 1e-15 * (1.0 + fabs(X))) { break; }
		}

		AssertAlways(X > -1.0 && X < 1.0);
		F64 V = 0.5 * (1.0 + X);
		AssertAlways(J == 0 || V < GJNodes[J - 1]);
		F64 DP = DerivScale * JacobiP(N_GJ - 1, 1.0, P->Alpha, X);
		F64 Weight = 1.0 / ((1.0 - X) * (1.0 + X) * DP * DP);
		F64 First = pow(V, -B) * f(Dt * V, P);
		GJNodes[J] = V;
		GJWeights[J] = Dt * Weight * First;
	}
}

