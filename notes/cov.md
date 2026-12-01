# Building the interval covariance matrix

`MakeCorrMatrix` builds the covariance of the noise contributed by **one time interval**. With `N` steps of width `h = T/N`, row 0 is the Brownian increment over that interval. Rows 1 through `N` are the kernel integrals from that same interval to each future date. The result is a symmetric `(N+1) × (N+1)` covariance matrix. Its diagonal contains variances. The model's state-dependent volatility and the factor `1/Lambda` enter later, when the path is updated. [Sampler source](../src/sampler.cpp)

## What goes into each entry

Let `v` run from 0 to 1 after reversing and rescaling time inside the first interval. In the formulas below, `^` denotes a power. The code's `MLQuadEval(x, Q)` evaluates the Mittag-Leffler function at `-x`.

```text
weight[0](v) = 1
weight[i](v) = f(h * (i - 1 + v))                 for i >= 1
C[i,j]       = h * integral from 0 to 1 of weight[i](v) * weight[j](v) dv

R(t) = E(Alpha, 1, -Lambda * t^Alpha)
f(t) = Lambda * t^(Alpha - 1) * E(Alpha, Alpha, -Lambda * t^Alpha)
```

**Brownian row.** Set `C[0,0] = h`. Since `f(t) = -R'(t)`, each `C[0,j]` is the drop in `R` between `(j-1)*h` and `j*h`. Start with `R(0) = 1`, carry the last value forward, and copy each entry to `C[j,0]`.

**Smooth block, `i,j >= 2`.** Both kernel arguments are at least `h`. Evaluate `f` at 20 Gauss–Legendre nodes per lag and cache the values. Table row 0 holds the values for covariance row 2. Each upper-triangle entry is a weighted dot product, mirrored immediately to the lower triangle.

```text
F[i-2,q] = f(h * (i - 1 + GLNodes[q]))
C[i,j]   = h * sum over q of GLWeights[q] * F[i-2,q] * F[j-2,q]
```

**Cross terms, `i = 1, j >= 2`.** The factor `f(h*v)` contains the singular power `v^(Alpha-1)`. Set `u = v^Alpha`, so `v^(Alpha-1) dv = du / Alpha`. The resulting integral uses the same 20 Gauss–Legendre nodes on `[0,1]` as the smooth block. Each node supplies a different coordinate for the two kernel factors. The weights include the interval width through `z`.

```text
z           = Lambda * h^Alpha
u           = GLNodes[q]
LagNodes[q] = u^(1/Alpha)
Weights[q]  = GLWeights[q] * (z / Alpha) * E(Alpha, Alpha, -z*u)
C[1,j]      = sum over q of Weights[q] * f(h * (j - 1 + LagNodes[q]))
```

**First kernel variance, `C[1,1]`.** Here the integrand is `f(h*v)^2`, so its singular power is `v^(2*Alpha-2)`. The substitution `v = u^p`, with `p = Alpha/(2*Alpha-1)`, changes that power, including the Jacobian, to `u^(Alpha-1)`. The diagonal uses a dedicated 20-point Gauss–Jacobi rule for this weight. Define `Reg(u) = u^(1-Alpha) * f(h*u)`. Dividing by `Reg(u)` cancels the first factor already included in `GJWeights`.

```text
u            = GJNodes[q]
GJWeights[q] = h * JacobiWeight[q] * Reg(u)
C[1,1]       = sum over q of GJWeights[q] * p * Reg(u^p)^2 / Reg(u)
```

## Numerical checks

With `Alpha = 0.6`, `Lambda = 2`, `T = 1`, and `N = 2`, the computed matrix is

```text
0.5000000000   0.6634678689   0.1009611000
0.6634678689   4.4086949713   0.1703903281
0.1009611000   0.1703903281   0.0217983380
```

Independent integration gives `C[1,1] = 4.4086944348` and `C[1,2] = 0.1703903236`. The reference uses an independent Mittag-Leffler evaluator, adaptive integration for the singular entries, and a 64-point rule for the smooth block. The four example grids (`N = 1, 2, 16, 128`) and the 12 pilot configurations all produced finite, exactly symmetric matrices with positive diagonal entries on this host. [Reference implementation](/home/saad.souilmi/dev_cpp/qrh_calib/scripts/rank_truncation/reference_pilot.py:42)

The table gives the worst errors across `N = 128, 256, 512`. Each covariance discrepancy is divided by `sqrt(Cref[i,i] * Cref[j,j])`. In all 12 cases, `C[1,2]` was the worst entry, tied with its symmetric copy.

| Pilot case | Alpha | Lambda | T | Previous cross-row error | Current cross-row error | Relative error in C[1,1] |
|:--|--:|--:|--:|--:|--:|--:|
| Mild | 0.85 | 0.1 | 1 | 2.47e-9 | 1.28e-8 | 3.26e-10 |
| Central | 0.60 | 1 | 1 | 4.77e-6 | 3.14e-9 | 2.94e-9 |
| Boundary | 0.51 | 3 | 1 | 3.51e-5 | 5.46e-11 | 2.22e-15 |
| Stress | 0.51 | 5 | 4.83504449 | 1.50e-4 | 9.54e-11 | 1.24e-11 |

### Why the old cross-row rule produced a negative eigenvalue

**Cause.** For `C[1,j]` with `j >= 2`, the old 20-point Gauss–Jacobi rule accounted for the singular weight `v^(Alpha-1)`. The remaining Mittag-Leffler factor was finite at zero, but its first varying term was proportional to `v^Alpha`. Since `Alpha < 1`, its slope grows without bound as `v` approaches zero. The 20 nodes resolved that endpoint poorly in the stress case. The largest standardized error was `1.50e-4` at `C[1,2]`.

**How we isolated it.** In the exact matrix, the variance of any linear combination of coordinates is the integral of a square. Some combinations have variance very close to zero. Because the code integrates different blocks separately, an error in the cross row can push one of those variances below zero even when the matrix is symmetric. At `N = 128` in the stress case, the smallest eigenvalue after scaling to unit variance was `-1.12e-8`. Replacing only `C[1,j]` for `j >= 2` and their symmetric copies with reference values moved it to `-6.68e-13`. This isolated the cross row as the main source of the original discrepancy.

**Fix.** Set `u = v^Alpha` before applying the 20-point Gauss–Legendre rule. The Jacobian absorbs `v^(Alpha-1)`, and the Mittag-Leffler argument becomes linear in `u`. The other kernel is evaluated at `h * (j - 1 + u^(1/Alpha))`, which stays at least `h`. With this substitution, the stress-case error at `C[1,2]` fell to `9.54e-11`. The separate Gauss–Jacobi calculation for `C[1,1]` gave bit-for-bit identical values on all 16 test grids.

**Effect on factorization.** At `N = 128`, the corrected stress matrix has a smallest eigenvalue of `-6.65e-13` after scaling to unit variance. The independent reference gives `-3.26e-14`. Both values are slightly negative. The first seven Cholesky pivots in the corrected matrix were positive, but a full Cholesky factorization can still fail.

The builder assumes a positive step count. With `N = 0`, the unsigned `NSteps - 1` underflows before scratch allocation. At `N = 1`, the smooth block is empty and the current allocation check depends on `malloc(0)` returning a non-null pointer.

## CPU build time

![Mean CPU time per covariance matrix for O2 and Ofast from 16 to 2048 steps](cov_timings.png)

Both builds use G++ 11.4.0 and `-march=native`. Switching from `-O2` to `-Ofast` reduced the mean time from 15.568 ms to 5.674 ms at 1,024 steps and from 79.767 ms to 47.009 ms at 2,048 steps.

| N | O2 (ms) | Ofast (ms) | Speedup |
|--:|--:|--:|--:|
| 16 | 0.100 ± 0.005 | 0.075 ± 0.003 | 1.34× |
| 32 | 0.176 ± 0.007 | 0.118 ± 0.005 | 1.49× |
| 64 | 0.346 ± 0.016 | 0.211 ± 0.018 | 1.64× |
| 128 | 0.749 ± 0.028 | 0.405 ± 0.034 | 1.85× |
| 256 | 1.831 ± 0.076 | 0.840 ± 0.038 | 2.18× |
| 512 | 5.007 ± 0.141 | 2.085 ± 0.083 | 2.40× |
| 1024 | 15.568 ± 0.211 | 5.674 ± 0.276 | 2.74× |
| 2048 | 79.767 ± 1.384 | 47.009 ± 1.498 | 1.70× |

Each build ran three sweeps on the same pinned Intel Xeon Gold 6134 core. Each sweep used three warmups and 32 timed matrices per size. The table and error bars report the pooled mean and sample standard deviation over 96 matrices per build and size. Both axes are logarithmic. The timed call includes matrix allocation and all covariance entries. Model setup precedes the timed loop. [Profiler source](../src/bin/profile_cov.cpp)

All eight grids used `Alpha = 0.6`, `Lambda = 2`, `T = 1`, and 20 quadrature nodes. Between the `-O2` and `-Ofast` builds, the largest absolute difference divided by `sqrt(C_O2[i,i] * C_O2[j,j])` was `3.75e-12`.
