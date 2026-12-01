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

**Cross terms, `i = 1, j >= 2`.** The factor `f(h*v)` is singular at zero. Define `Reg(v) = v^(1-Alpha) * f(h*v)`, which stays finite there. The code generates a 20-point Gauss–Jacobi rule on `[0,1]` with weight function `v^(Alpha-1)`. The stored weight includes the interval width and the regularized first factor:

```text
GJWeights[q] = h * JacobiWeight[q] * Reg(GJNodes[q])
C[1,j]       = sum over q of GJWeights[q] * f(h * (j - 1 + GJNodes[q]))
```

**First kernel variance, `C[1,1]`.** Here the integrand is `f(h*v)^2`, so its singular power is `v^(2*Alpha-2)`. The substitution `v = u^p`, with `p = Alpha/(2*Alpha-1)`, changes that power, including the Jacobian, to `u^(Alpha-1)`. This lets the diagonal reuse the cross-term nodes and weights. Dividing by `Reg(u)` cancels the first factor already included in `GJWeights`. The code evaluates `Reg` directly through the Mittag-Leffler function.

```text
C[1,1] = sum over q of GJWeights[q] * p * Reg(u^p)^2 / Reg(u)
         where u = GJNodes[q]
```

## Numerical checks

For `Alpha = 0.6`, `Lambda = 2`, `T = 1`, and `N = 2`, the current implementation produces:

```text
0.5000000000   0.6634678689   0.1009611000
0.6634678689   4.4086949713   0.1703289603
0.1009611000   0.1703289603   0.0217983380
```

Independent integration gives `C[1,1] = 4.4086944348` and `C[1,2] = 0.1703903236`. The one- and two-step grids and the 12 original pilot configurations all produced finite, exactly symmetric matrices with positive diagonal entries on this host. The reference uses an independent Mittag-Leffler evaluator, adaptive integration for the singular entries, and a 64-point rule for the smooth block. [Reference implementation](/home/saad.souilmi/dev_cpp/qrh_calib/scripts/rank_truncation/reference_pilot.py:42)

The table gives the worst errors across `N = 128, 256, 512`. Each covariance discrepancy is divided by `sqrt(Cref[i,i] * Cref[j,j])`. In all 12 cases, `C[1,2]` was the worst entry, tied with its symmetric copy.

| Pilot case | Alpha | Lambda | T | Largest standardized entry error | Largest relative error in C[1,1] |
|:--|--:|--:|--:|--:|--:|
| Mild | 0.85 | 0.1 | 1 | 2.47e-9 | 3.26e-10 |
| Central | 0.60 | 1 | 1 | 4.77e-6 | 2.94e-9 |
| Boundary | 0.51 | 3 | 1 | 3.51e-5 | 2.22e-15 |
| Stress | 0.51 | 5 | 4.83504449 | 1.50e-4 | 1.24e-11 |

### Why the cross terms matter for factorization

The exact matrix is positive semidefinite because the variance of any weighted combination of its coordinates is the integral of a square. The implementation approximates different blocks with different quadrature rules. It enforces symmetry, but the assembled entries can still give a negative variance in a direction whose true variance is very small.

At `N = 128` in the stress case, scaling each coordinate to unit variance gave a smallest eigenvalue of `-1.12e-8`. The same calculation on the reference gave `-3.26e-14`. Replacing **only** the computed cross terms and their symmetric copies with reference values moved the smallest eigenvalue to `-6.68e-13`. The first four Cholesky pivots were positive in this case, but an ordinary full Cholesky factorization failed. Entrywise accuracy, especially of `C[1,1]` alone, does not certify a dense reference factor.

A separate experiment kept the same kernel evaluator and changed the cross-term integral to `u = v^Alpha`. With `z = Lambda * h^Alpha`, the transformed integrand is:

```text
(z / Alpha) * E(Alpha, Alpha, -z*u) * f(h * (j - 1 + u^(1/Alpha)))
```

A 20-point Gauss–Legendre rule on this expression reduced the maximum standardized cross-term error from `1.50e-4` to `9.54e-11` in that stress case. This experiment isolates an accuracy improvement to the cross row. The timings below use the current Gauss–Jacobi code.

The builder assumes a positive step count. With `N = 0`, the unsigned `NSteps - 1` underflows before scratch allocation. At `N = 1`, the smooth block is empty and the current allocation check depends on `malloc(0)` returning a non-null pointer.

## CPU build time

![Mean CPU time per matrix for the current covariance builder compiled with O2 and with Ofast plus link-time optimization, from 16 to 2048 steps](cov_timings.png)

The same profiler was compiled twice with G++ 11.4.0. The baseline uses `-O2 -march=native`. The aggressive build uses `-Ofast -march=native -flto`, enabling fast floating-point math and link-time optimization. At 1,024 steps the mean fell from 12.517 ms to 4.333 ms. At 2,048 steps it fell from 59.314 ms to 37.061 ms.

| N | O2 (ms) | Ofast + LTO (ms) | Speedup |
|--:|--:|--:|--:|
| 16 | 0.073 ± 0.001 | 0.061 ± 0.002 | 1.19× |
| 32 | 0.128 ± 0.003 | 0.095 ± 0.004 | 1.34× |
| 64 | 0.252 ± 0.020 | 0.159 ± 0.005 | 1.58× |
| 128 | 0.533 ± 0.015 | 0.301 ± 0.009 | 1.77× |
| 256 | 1.295 ± 0.067 | 0.633 ± 0.018 | 2.05× |
| 512 | 3.553 ± 0.181 | 1.597 ± 0.034 | 2.23× |
| 1024 | 12.517 ± 1.385 | 4.333 ± 0.070 | 2.89× |
| 2048 | 59.314 ± 3.946 | 37.061 ± 2.778 | 1.60× |

Both binaries ran on the same pinned Intel Xeon Gold 6134 core, twice each in O2, Ofast, Ofast, O2 order. Each sweep used three warmups and 32 timed matrices per size. The table and error bars show the pooled mean and sample standard deviation across 64 matrices per build and size. Both axes are logarithmic. The timed call includes matrix allocation and all covariance entries. Model setup precedes the timed loop. [Profiler source](../src/bin/profile_cov.cpp)

All eight grids used `Alpha = 0.6`, `Lambda = 2`, `T = 1`, and 20 quadrature nodes. Since `-Ofast` relaxes floating-point semantics, every output entry was also compared across builds. The largest absolute difference divided by `sqrt(C_O2[i,i] * C_O2[j,j])` was `3.75e-12` on these inputs.
