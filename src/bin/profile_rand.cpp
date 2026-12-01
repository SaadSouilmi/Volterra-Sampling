#include <stdio.h>

#include "../include_all.h"
#include "../include_all.cpp"

I32
main()
{
	const I32 Warmup = 3;
	const I32 NBatches = 32;
	const F64 NsPerTick = TSCToWall(1, TimeUnit_Ns);
	rng R = {};
	RandomSeed(&R, 1234, 1);

	printf("   N     r    ticks/vector     ns/vector (mean ± sd)     vectors/s\n");
	for (I32 N = 16; N <= 2048; N *= 2) {
		const I32 Ranks[] = {3, 4, N};
		for (I32 Rank : Ranks) {
			matrix B{.NRows = (U64)N, .NCols = (U64)Rank};
			vector X{.N = B.NRows}, Z{.N = B.NCols};
			MatInit(&B);
			VecInit(&X);
			VecInit(&Z);
			for (U64 i = 0; i < B.NRows * B.NCols; ++i) {
				B.Data[i] = 2.0 * RandomUniform(&R) - 1.0;
			}

			// Keep dense cases short and batch small draws to amortize timer reads.
			I32 Draws = Max(1, Min(1024, 262144 / (N * Rank)));
			profile_stats Profile = {};
			for (I32 Batch = -Warmup; Batch < NBatches; ++Batch) {
				U64 Start = ReadTSC();
				for (I32 j = 0; j < Draws; ++j) {
					asm volatile("" : : "r"(X.Data) : "memory");
				}
				U64 Overhead = ReadTSC() - Start;

				Start = ReadTSC();
				for (I32 j = 0; j < Draws; ++j) {
					RandomNormalM(&R, &X, &Z, &B);
					asm volatile("" : : "r"(X.Data) : "memory");
				}
				U64 Elapsed = ReadTSC() - Start;
				if (Batch >= 0) {
					IncrementStats(&Profile, Elapsed > Overhead ? Elapsed - Overhead : 0);
				}
			}

			F64 Ticks = Profile.AvgTicks / Draws;
			F64 Ns = Ticks * NsPerTick;
			F64 StdNs = Profile.StdTicks * NsPerTick / Draws;
			printf("%4d  %4d    %12.1f    %10.1f ± %-9.1f    %10.0f\n",
			       N, Rank, Ticks, Ns, StdNs, 1e9 / Ns);
		}
	}
}
