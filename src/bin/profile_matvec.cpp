#include <stdio.h>

#include "../include_all.h"
#include "../include_all.cpp"

I32
main()
{
	const I32 Warmup = 3;
	const I32 NBatches = 32;
	const I32 EntriesPerBatch = 4 * 1024 * 1024;
	const F64 NsPerTick = TSCToWall(1, TimeUnit_Ns);
	rng R = {};
	RandomSeed(&R, 1234, 1);

	printf("   N     r    ticks/call     ns/call (mean ± sd)     GFLOP/s\n");
	for (I32 N = 128; N <= 2048; N *= 2) {
		for (I32 Rank = 16; Rank <= N; Rank *= 2) {
			matrix B{.NRows = (U64)N, .NCols = (U64)Rank};
			vector X{.N = B.NRows}, Z{.N = B.NCols};
			MatInit(&B);
			VecInit(&X);
			VecInit(&Z);
			for (U64 i = 0; i < B.NRows * B.NCols; ++i) {
				B.Data[i] = 2.0 * RandomUniform(&R) - 1.0;
			}
			for (U64 j = 0; j < Z.N; ++j) {
				Z.Data[j] = RandomNormal(&R);
			}

			I32 Calls = Max(1, EntriesPerBatch / (N * Rank));
			U64 Overhead = UINT64_MAX;
			for (I32 Batch = 0; Batch < Warmup; ++Batch) {
				U64 Start = ReadTSC();
				for (I32 j = 0; j < Calls; ++j) {
					asm volatile("" : : "r"(X.Data) : "memory");
				}
				U64 Elapsed = ReadTSC() - Start;
				Overhead = Min(Overhead, Elapsed);
			}

			profile_stats Profile = {};
			for (I32 Batch = -Warmup; Batch < NBatches; ++Batch) {
				U64 Start = ReadTSC();
				for (I32 j = 0; j < Calls; ++j) {
					MatVecMul(&X, &B, &Z);
					asm volatile("" : : "r"(X.Data) : "memory");
				}
				U64 Elapsed = ReadTSC() - Start;
				if (Batch >= 0) {
					AssertAlways(Elapsed > Overhead);
					IncrementStats(&Profile, Elapsed - Overhead);
				}
			}

			F64 Ticks = Profile.AvgTicks / Calls;
			F64 Ns = Ticks * NsPerTick;
			F64 StdNs = Profile.StdTicks * NsPerTick / Calls;
			printf("%4d  %4d    %10.1f    %10.1f ± %-9.1f    %7.3f\n",
			       N, Rank, Ticks, Ns, StdNs, 2.0 * N * Rank / Ns);
		}
	}
}
