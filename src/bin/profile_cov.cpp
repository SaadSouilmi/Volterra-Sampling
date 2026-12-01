#include <stdio.h>

#include "../include_all.h"
#include "../include_all.cpp"

I32
main()
{
	const I32 Warmup = 3;
	const I32 NBatches = 32;
	const F64 T = 1.0;
	model_params P = MakeParams(0.6, 2.0, -0.5, 1.0, 1.0);
	GetTSCCalibration();

	for (I32 N = 16; N <= 2048; N *= 2) {
		F64 Dt = T / N;
		matrix C = {};
		profile_stats Profile = {};

		for (I32 J = 0; J < Warmup; ++J) {
			MakeCorrMatrix(&C, N, Dt, &P);
		}

		for (I32 B = 0; B < NBatches; ++B) {
			U64 Start = ReadTSC();
			MakeCorrMatrix(&C, N, Dt, &P);
			asm volatile("" : : "r"(C.Data) : "memory"); // Keep matrix writes inside the timed region.
			U64 Elapsed = ReadTSC() - Start;
			IncrementStats(&Profile, Elapsed);
		}

		printf("N = %4d    %.3f ± %.3f ms / matrix\n", N,
		       TSCToWall(Profile.AvgTicks, TimeUnit_Ms),
		       TSCToWall(Profile.StdTicks, TimeUnit_Ms));
		free(C.Data);
	}
}
