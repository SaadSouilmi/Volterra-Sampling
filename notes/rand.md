# Sampling multivariate normals

I draw $r$ independent standard normals into $Z$, then compute a single matrix-vector product $X = BZ$. Each of the $N$ rows of $B$ gives one coordinate of $X$. The resulting vector has mean zero and covariance $BB^\top$. [Sampler](../src/random.cpp)

Throughput is measured in **complete vectors per second** on one pinned Intel Xeon Gold 6134 core. Each draw reuses the same prebuilt $N \times r$ factor and buffers. The timings include both Gaussian generation and multiplication. [Profiler](../src/bin/profile_rand.cpp)

![Multivariate normal sampling throughput versus vector length on logarithmic axes. At 2,048 coordinates, rank 3 yields 267,765 vectors per second, rank 4 yields 227,546, and full rank yields 206.](rand_throughput.png)

| Vector length $N$ | Rank 3 | Rank 4 | Full rank ($r=N$) |
|---:|---:|---:|---:|
| 16 | 19,237,659 | 16,635,390 | 4,858,396 |
| 32 | 12,551,502 | 10,083,827 | 1,100,249 |
| 64 | 6,888,226 | 6,051,874 | 320,785 |
| 128 | 3,960,098 | 3,335,473 | 64,521 |
| 256 | 2,028,974 | 1,722,053 | 14,995 |
| 512 | 1,041,341 | 917,119 | 3,624 |
| 1,024 | 537,486 | 461,566 | 888 |
| 2,048 | 267,765 | 227,546 | 206 |

Run `./run.sh profile_rand` to repeat the sweep.

## Profiling the MatVec product

I time `MatVecMul` on a fixed $N \times r$ matrix and input vector. Each call clears the output and computes $N$ dot products of length $r$. Counting one multiply and one add per entry gives $2Nr$ FLOPs per call, so the rate in GFLOP/s is $2Nr$ divided by the mean nanoseconds per call. Matrix setup and random number generation happen before timing. [Profiler](../src/bin/profile_matvec.cpp)

![Matrix-vector throughput versus column count. Five colored lines represent row counts from 128 to 2,048, each ending at the labeled square matrix.](matvec_gflops.png)

Each line follows one row count $N$ and ends at $r=N$. The plot and table use the mean time across three sweeps on one pinned Intel Xeon Gold 6134 core, compiled with G++ 11.4.0 at `-O2 -march=native`. Each sweep uses 3 warmup batches and 32 timed batches per size, with empty-loop timing overhead subtracted. The whiskers show the lowest and highest GFLOP/s across the three sweeps.

| Rows $N$ / columns $r$ | 16 | 32 | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 3.670 | 2.341 | 2.703 | 2.131 |  |  |  |  |
| 256 | 3.909 | 2.432 | 2.528 | 2.131 | 1.968 |  |  |  |
| 512 | 3.828 | 2.652 | 2.455 | 2.065 | 1.957 | 1.868 |  |  |
| 1,024 | 3.678 | 2.520 | 2.452 | 2.114 | 1.969 | 1.903 | 1.868 |  |
| 2,048 | 3.843 | 2.661 | 2.681 | 2.006 | 1.952 | 1.885 | 1.815 | 1.703 |

At 2,048 rows, the 16-column product took 17.1 µs per call. The square product took 4.92 ms. Run `taskset -c 0 bash run.sh profile_matvec` to repeat one sweep on the same core.
