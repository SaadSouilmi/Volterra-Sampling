# Building the interval covariance matrix

`MakeCorrMatrix` builds the covariance of the noise contributed by **one time interval**. With $N$ steps of width $h=T/N$, row 0 is the Brownian increment over that interval. Rows 1 through $N$ are the kernel integrals from that same interval to each future date. The result is a symmetric $(N+1)\times(N+1)$ covariance matrix. Its diagonal contains variances. The model's state-dependent volatility and the factor $1/\lambda$ enter later, when the path is updated. [Sampler source](../src/sampler.cpp)

## What goes into each entry

Let $v\in[0,1]$ denote reversed, rescaled time within the interval. The code's `MLQuadEval(x, Q)` evaluates the Mittag-Leffler function at $-x$. The resolvent $R$ and kernel $f$ are

$$
\begin{aligned}
R(t) &= E_{\alpha,1}(-\lambda t^\alpha),\\
f(t) &= \lambda t^{\alpha-1} E_{\alpha,\alpha}(-\lambda t^\alpha).
\end{aligned}
$$

With one weight function per coordinate, the covariance entries are

$$
w_0(v)=1,\qquad
w_i(v)=f\bigl(h(i-1+v)\bigr)\quad (1\le i\le N),\qquad
C_{ij}=h\int_0^1 w_i(v)\,w_j(v)\,dv.
$$

**Brownian row.** Set $C_{00}=h$. Since $f(t)=-R'(t)$, each entry is the drop in $R$ over one step. Start with $R(0)=1$, carry the last value forward, and copy each entry to its symmetric position.

$$
C_{0j}=C_{j0}=R\bigl((j-1)h\bigr)-R(jh),\qquad 1\le j\le N.
$$

**Smooth block ($i,j\ge 2$).** Both kernel arguments are at least $h$. Let $u_q$ and $\omega_q$ denote the 20 Gauss–Legendre nodes and weights on $[0,1]$, stored in `GLNodes` and `GLWeights`. Cache the kernel values for each lag. Table row 0 holds the values for covariance row 2. Each upper-triangle entry is a weighted dot product, mirrored to the lower triangle.

$$
F_{i-2,q}=f\bigl(h(i-1+u_q)\bigr),\qquad
C_{ij}\approx h\sum_{q=0}^{19}\omega_q F_{i-2,q}F_{j-2,q}.
$$

**Cross terms ($i=1,\ j\ge 2$).** The factor $f(hv)$ contains the singular power $v^{\alpha-1}$. Set $u=v^\alpha$, so $v^{\alpha-1}\,dv=du/\alpha$. The transformed integral uses the same Gauss–Legendre rule. With $z=\lambda h^\alpha$, precompute the lag coordinates $v_q$ (`LagNodes`) and weights $W_q$ (`Weights`). The interval width is already included through $z$.

$$
\begin{aligned}
v_q &= u_q^{1/\alpha},\\
W_q &= \omega_q\,\frac{z}{\alpha}\,E_{\alpha,\alpha}(-z u_q),\\
C_{1j} &\approx \sum_{q=0}^{19} W_q\,f\bigl(h(j-1+v_q)\bigr).
\end{aligned}
$$

**First kernel variance ($C_{11}$).** The integrand $f(hv)^2$ has singular power $v^{2\alpha-2}$. Set $v=u^p$ with $p=\alpha/(2\alpha-1)$. Including the Jacobian gives $v^{2\alpha-2}\,dv=p\,u^{\alpha-1}\,du$. Let $\xi_q$ and $\eta_q$ be the nodes and weights of the 20-point Gauss–Jacobi rule for $u^{\alpha-1}$ on $[0,1]$. Define the regular part $g_h(u)=u^{1-\alpha}f(hu)$. The stored weights $W_q^{\mathrm{GJ}}$ (`GJWeights`) include one factor of $g_h(\xi_q)$, which the denominator cancels.

$$
W_q^{\mathrm{GJ}}=h\,\eta_q\,g_h(\xi_q),\qquad
C_{11}\approx
\sum_{q=0}^{19} W_q^{\mathrm{GJ}}\,p\,\frac{g_h(\xi_q^p)^2}{g_h(\xi_q)}.
$$

## Numerical checks

With $\alpha=0.6$, $\lambda=2$, $T=1$, and $N=2$, the computed matrix is

$$
C \approx
\begin{bmatrix}
0.5000000000 & 0.6634678689 & 0.1009611000\\
0.6634678689 & 4.4086949713 & 0.1703903281\\
0.1009611000 & 0.1703903281 & 0.0217983380
\end{bmatrix}.
$$

Independent integration gives $C_{11}=4.4086944348$ and $C_{12}=0.1703903236$. The reference uses an independent Mittag-Leffler evaluator, adaptive integration for the singular entries, and a 64-point rule for the smooth block. The four example grids ($N\in\{1,2,16,128\}$) and the 12 pilot configurations all produced finite, exactly symmetric matrices with positive diagonal entries on this host. [Reference implementation](/home/saad.souilmi/dev_cpp/qrh_calib/scripts/rank_truncation/reference_pilot.py:42)

The table gives the worst errors across $N\in\{128,256,512\}$. Each covariance discrepancy is divided by $\sqrt{C^{\mathrm{ref}}_{ii}C^{\mathrm{ref}}_{jj}}$. In all 12 cases, $C_{12}$ was the worst entry, tied with its symmetric copy.

| Pilot case | $\alpha$ | $\lambda$ | $T$ | Previous cross-row error | Current cross-row error | Relative error in $C_{11}$ |
|:--|--:|--:|--:|--:|--:|--:|
| Mild | 0.85 | 0.1 | 1 | $2.47\times10^{-9}$ | $1.28\times10^{-8}$ | $3.26\times10^{-10}$ |
| Central | 0.60 | 1 | 1 | $4.77\times10^{-6}$ | $3.14\times10^{-9}$ | $2.94\times10^{-9}$ |
| Boundary | 0.51 | 3 | 1 | $3.51\times10^{-5}$ | $5.46\times10^{-11}$ | $2.22\times10^{-15}$ |
| Stress | 0.51 | 5 | 4.83504449 | $1.50\times10^{-4}$ | $9.54\times10^{-11}$ | $1.24\times10^{-11}$ |

### Why the old cross-row rule produced a negative eigenvalue

**Cause.** For $C_{1j}$ with $j\ge 2$, the old 20-point Gauss–Jacobi rule accounted for the singular weight $v^{\alpha-1}$. The remaining Mittag-Leffler factor was finite at zero, but its first varying term was proportional to $v^\alpha$. Since $\alpha<1$, its slope grows without bound as $v$ approaches zero. The 20 nodes resolved that endpoint poorly in the stress case. The largest standardized error was $1.50\times10^{-4}$ at $C_{12}$.

**How we isolated it.** In the exact matrix, the variance of any linear combination of coordinates is the integral of a square. Some combinations have variance very close to zero. Because the code integrates different blocks separately, an error in the cross row can push one of those variances below zero even when the matrix is symmetric. At $N=128$ in the stress case, the smallest eigenvalue after scaling to unit variance was $-1.12\times10^{-8}$. Replacing only $C_{1j}$ for $j\ge 2$ and their symmetric copies with reference values moved it to $-6.68\times10^{-13}$. This isolated the cross row as the main source of the original discrepancy.

**Fix.** Set $u=v^\alpha$ before applying the 20-point Gauss–Legendre rule. The Jacobian absorbs $v^{\alpha-1}$, and the Mittag-Leffler argument becomes linear in $u$. The other kernel is evaluated at $h(j-1+u^{1/\alpha})$, which stays at least $h$. With this substitution, the stress-case error at $C_{12}$ fell to $9.54\times10^{-11}$. The separate Gauss–Jacobi calculation for $C_{11}$ gave bit-for-bit identical values on all 16 test grids.

**Effect on factorization.** At $N=128$, the corrected stress matrix has a smallest eigenvalue of $-6.65\times10^{-13}$ after scaling to unit variance. The independent reference gives $-3.26\times10^{-14}$. Both values are slightly negative. The first seven Cholesky pivots in the corrected matrix were positive, but a full Cholesky factorization can still fail.

The builder assumes a positive step count. With $N=0$, the unsigned `NSteps - 1` underflows before scratch allocation. At $N=1$, the smooth block is empty and the current allocation check depends on `malloc(0)` returning a non-null pointer.

## CPU build time

![Mean CPU time per covariance matrix for O2 and Ofast from 16 to 2048 steps](cov_timings.png)

Both builds use G++ 11.4.0 and `-march=native`. Switching from `-O2` to `-Ofast` reduced the mean time from 15.568 ms to 5.674 ms at 1,024 steps and from 79.767 ms to 47.009 ms at 2,048 steps.

| $N$ | O2 (ms) | Ofast (ms) | Speedup |
|--:|--:|--:|--:|
| 16 | $0.100\pm 0.005$ | $0.075\pm 0.003$ | $1.34\times$ |
| 32 | $0.176\pm 0.007$ | $0.118\pm 0.005$ | $1.49\times$ |
| 64 | $0.346\pm 0.016$ | $0.211\pm 0.018$ | $1.64\times$ |
| 128 | $0.749\pm 0.028$ | $0.405\pm 0.034$ | $1.85\times$ |
| 256 | $1.831\pm 0.076$ | $0.840\pm 0.038$ | $2.18\times$ |
| 512 | $5.007\pm 0.141$ | $2.085\pm 0.083$ | $2.40\times$ |
| 1024 | $15.568\pm 0.211$ | $5.674\pm 0.276$ | $2.74\times$ |
| 2048 | $79.767\pm 1.384$ | $47.009\pm 1.498$ | $1.70\times$ |

Each build ran three sweeps on the same pinned Intel Xeon Gold 6134 core. Each sweep used three warmups and 32 timed matrices per size. The table and error bars report the pooled mean and sample standard deviation over 96 matrices per build and size. Both axes are logarithmic. The timed call includes matrix allocation and all covariance entries. Model setup precedes the timed loop. [Profiler source](../src/bin/profile_cov.cpp)

All eight grids used $\alpha=0.6$, $\lambda=2$, $T=1$, and 20 quadrature nodes. Between the `-O2` and `-Ofast` builds, the largest absolute difference divided by $\sqrt{C^{\mathrm{O2}}_{ii}C^{\mathrm{O2}}_{jj}}$ was $3.75\times10^{-12}$.

## Sampling from a covariance or correlation matrix

**Starting from a covariance matrix.** Let $C$ be the target covariance and $\mu$ the mean vector. Choose a factor $B$ such that $BB^\top=C$. If $B$ has $r$ columns, draw $r$ independent standard normals, collected in $Z\sim\mathcal N(0,I_r)$. Then

$$
X=\mu+BZ,\qquad \operatorname{Cov}(X)=B I_r B^\top=C.
$$

For the sampler's centred interval increments, $\mu=0$. An exact factorisation $C=LDL^\top$ with nonnegative diagonal $D$ gives $B=L\sqrt D$.

**Starting from a correlation matrix.** Let $A$ be the correlation matrix and choose $H$ such that $HH^\top=A$. Then $Y=HZ$ gives centred Gaussian coordinates with unit variance and correlations $A$. To obtain the desired marginal standard deviations $s_i$, multiply each coordinate by $s_i$ and add its mean. With $S=\operatorname{diag}(s_0,\ldots,s_N)$,

$$
X=\mu+SY=\mu+SHZ,\qquad
\operatorname{Cov}(X)=SAS,\qquad
C_{ij}=s_i A_{ij}s_j.
$$

The marginal scales $s_i$ are additional inputs when starting from correlations alone. If $C$ is already available and has positive diagonal entries, standardise it before factorisation using

$$
s_i=\sqrt{C_{ii}},\qquad A_{ij}=\frac{C_{ij}}{s_i s_j}.
$$

Every $A_{ii}=1$, so each $LDL^\top$ pivot measures the fraction of that coordinate's original variance left after the earlier factors. This scaling preserves the number of negative eigenvalues in exact arithmetic.

For $A=LDL^\top$, take $H=L\sqrt D$. In the original coordinate order, the sampling factor is $B=SH$, or $B_{ik}=s_i L_{ik}\sqrt{D_{kk}}$. If only $r$ positive pivots are retained, the covariance actually sampled is $B_rB_r^\top\approx C$.
