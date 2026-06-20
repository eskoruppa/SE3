# SE3

A closed-form, batched, numba-accelerated **SO(3) / SE(3) Lie-group toolbox** for
Python. It provides the exponential and logarithm maps, the right/left Jacobians
and their inverses, the large and small adjoints, group operations, and geodesic
interpolation — all written as closed-form expressions in the rotation angle with
analytic small-angle (Taylor) fall-backs, so they stay accurate and well-defined
as the angle goes to zero.

- **Vectorised.** Every function preserves arbitrary leading batch axes: a single
  element, a `(N,)` batch, or a `(N, M, …)` grid all work with no Python loop on
  the caller's side.
- **Accelerated when possible.** If [`numba`](https://numba.pydata.org/) is
  importable the kernels are JIT-compiled and cached; otherwise the package runs
  in pure NumPy.
- **Numerically robust.** Each formula that divides by `Ω`, `sin Ω`, `Ω³` or `Ω⁵`
  switches to its Taylor series below a small-angle threshold; `log_so3` has a
  dedicated eigen-axis branch at `Ω ≈ π`.

---

## Table of contents

- [Installation](#installation)
- [Conventions](#conventions)
- [Quick start](#quick-start)
- [Function reference](#function-reference) — the full list of public functions
- [Mathematical definitions](#mathematical-definitions) — formulas + Taylor expansions
- [Implementation notes](#implementation-notes)
- [Testing](#testing)
- [References](#references)

---

## Installation

```bash
# clone, then install (pyConDec is vendored — a plain clone is enough)
git clone https://github.com/eskoruppa/SE3.git
cd SE3
pip install .            # core (NumPy only)
pip install ".[numba]"   # with JIT acceleration
pip install ".[test]"    # with pytest
```

The only hard dependency is `numpy>=1.20`. `numba` is optional — without it the
same code runs unaccelerated. `pyConDec` (which supplies the `cond_jit`
decorator that conditionally enables numba) is vendored under
[`se3/pyConDec/`](se3/pyConDec/) and is also installable from PyPI
(`pip install pyConDec`).

---

## Conventions

| Object | Shape | Notes |
|---|---|---|
| Euler vector `Ω` | `(..., 3)` | rotation axis × angle; `Ω = ‖Ω‖` |
| Twist / se(3) vector `X` | `(..., 6)` | ordering `X = [Ω, ω]` — rotation first, translation-screw second |
| Rotation `R` | `(..., 3, 3)` | element of SO(3) |
| Group element `g` | `(..., 4, 4)` | homogeneous `g = [[R, r], [0, 1]]`, `R ∈ SO(3)`, `r ∈ ℝ³` |
| so(3) generator | `(..., 3, 3)` | antisymmetric |
| se(3) generator | `(..., 4, 4)` | block `[[hat(Ω), ω], [0, 0]]` |
| Adjoint / Jacobian | `(..., 6, 6)` | acts on twist coordinates |

- Components live on the **last** axis (vectors) or the **last two** axes
  (matrices); all leading axes are batch axes and are preserved.
- Group composition is ordinary matrix multiplication of the `(4, 4)` blocks.
- `Ω` (capital, scalar) denotes the rotation angle `‖Ω‖`; `Ω²` its square. In
  code the helpers take the squared angle `Om2` directly (it avoids a spurious
  `sqrt` in the Taylor branch).

---

## Quick start

```python
import numpy as np
import se3

# --- single elements ---------------------------------------------------------
Omega = np.array([0.1, -0.2, 0.3])          # so(3) Euler vector
R = se3.exp_so3(Omega)                       # (3, 3) rotation
assert np.allclose(se3.log_so3(R), Omega)    # round-trip

X = np.array([0.1, -0.2, 0.3, 1.0, 2.0, 3.0])  # se(3) twist [Omega, omega]
g = se3.exp_se3(X)                            # (4, 4) homogeneous transform
assert np.allclose(se3.log_se3(g), X)

# group algebra
g_inv = se3.inverse(g)
h = se3.compose(g, g_inv)                     # ≈ identity
p_moved = se3.act(g, np.array([1.0, 0.0, 0.0]))   # R p + r

# Jacobians and adjoints
JR  = se3.Jr_se3(X)        # (6, 6) right Jacobian
Adg = se3.Ad(g)            # (6, 6) large adjoint
mid = se3.sqrtm(g)         # geodesic midpoint, sqrtm(g) @ sqrtm(g) == g

# --- batched: any leading shape is fine --------------------------------------
Omegas = np.random.randn(128, 3)
Rs = se3.exp_so3(Omegas)                      # (128, 3, 3)
grid = np.random.randn(4, 5, 6)
gs = se3.exp_se3(grid)                         # (4, 5, 4, 4)
```

---

## Function reference

All names are re-exported from the package root: `from se3 import exp_se3, Jr, Ad, …`.
"`(..., k)`" denotes an input/output whose leading axes are arbitrary batch axes.

### Generators — [`se3/generators.py`](se3/generators.py)

| Function | Signature | Description |
|---|---|---|
| `hat_map` | `(..., 3) → (..., 3, 3)` or `(..., 6) → (..., 4, 4)` | coordinate vector → Lie-algebra generator; last axis 3 → so(3), 6 → se(3) |
| `vec_map` | `(..., 3, 3) → (..., 3)` or `(..., 4, 4) → (..., 6)` | inverse of `hat_map`: generator → coordinate vector |

### SO(3) — [`se3/so3.py`](se3/so3.py)

| Function | Signature | Description |
|---|---|---|
| `exp_so3` | `(..., 3) → (..., 3, 3)` | rotation `R = exp(hat(Ω))` via Rodrigues' formula |
| `log_so3` | `(..., 3, 3) → (..., 3)` | inverse Rodrigues: Euler vector `Ω` with `exp(hat(Ω)) = R` |
| `Ad_so3` | `(..., 3, 3) → (..., 3, 3)` | adjoint of `R` on Euler vectors — equals `R` itself |

### Jacobians — [`se3/jacobians.py`](se3/jacobians.py)

| Function | Signature | Description |
|---|---|---|
| `Jl_so3` | `(..., 3) → (..., 3, 3)` | left Jacobian of SO(3) |
| `Jr_so3` | `(..., 3) → (..., 3, 3)` | right Jacobian of SO(3) |
| `Jl_inv_so3` | `(..., 3) → (..., 3, 3)` | inverse left Jacobian of SO(3) |
| `Jr_inv_so3` | `(..., 3) → (..., 3, 3)` | inverse right Jacobian of SO(3) |
| `QL_block` | `(..., 6) → (..., 3, 3)` | lower-left coupling block of the SE(3) **left** Jacobian |
| `QR_block` | `(..., 6) → (..., 3, 3)` | lower-left coupling block of the SE(3) **right** Jacobian |
| `Jl_se3` | `(..., 6) → (..., 6, 6)` | left Jacobian of SE(3) |
| `Jr_se3` | `(..., 6) → (..., 6, 6)` | right Jacobian of SE(3) |
| `Jl_inv_se3` | `(..., 6) → (..., 6, 6)` | inverse left Jacobian of SE(3) |
| `Jr_inv_se3` | `(..., 6) → (..., 6, 6)` | inverse right Jacobian of SE(3) |
| `Jl` | `(..., 3\|6) → (..., 3, 3)\|(..., 6, 6)` | dispatcher: left Jacobian, SO(3) for last-axis 3, SE(3) for 6 |
| `Jr` | `(..., 3\|6) → …` | dispatcher: right Jacobian |
| `Jl_inv` | `(..., 3\|6) → …` | dispatcher: inverse left Jacobian |
| `Jr_inv` | `(..., 3\|6) → …` | dispatcher: inverse right Jacobian |

### SE(3) group — [`se3/se3.py`](se3/se3.py)

| Function | Signature | Description |
|---|---|---|
| `exp_se3` | `(..., 6) → (..., 4, 4)` | group element `g = exp(hat(X))` for twist `X = [Ω, ω]` |
| `log_se3` | `(..., 4, 4) → (..., 6)` | twist `X` with `exp(hat(X)) = g` |
| `compose` | `(..., 4, 4), (..., 4, 4) → (..., 4, 4)` | group product `g₁ g₂` (single element on either side broadcasts) |
| `inverse` | `(..., 4, 4) → (..., 4, 4)` | group inverse `g⁻¹` |
| `relative` | `(..., 4, 4), (..., 4, 4) → (..., 4, 4)` | relative transform `gₐ⁻¹ g_b` |
| `act` | `(..., 4, 4), (..., 3) → (..., 3)` | apply `g` to point(s): `p → R p + r` (either side broadcasts) |
| `from_Rr` | `(..., 3, 3), (..., 3) → (..., 4, 4)` | assemble `g` from rotation `R` and translation `r` |
| `to_Rr` | `(..., 4, 4) → (..., 3, 3), (..., 3)` | split `g` into `(R, r)` |

### Adjoints — [`se3/adjoint.py`](se3/adjoint.py)

| Function | Signature | Description |
|---|---|---|
| `Ad` | `(..., 4, 4) → (..., 6, 6)` | large adjoint `Ad_g`, maps twists between frames |
| `Ad_inv` | `(..., 4, 4) → (..., 6, 6)` | adjoint of the inverse, `Ad_{g⁻¹} = (Ad_g)⁻¹` |
| `ad` | `(..., 6) → (..., 6, 6)` | small adjoint `ad_X`, realises the Lie bracket |

### Interpolation — [`se3/interpolate.py`](se3/interpolate.py)

| Function | Signature | Description |
|---|---|---|
| `power` | `(..., 4, 4), float → (..., 4, 4)` | geodesic power `gᵗ = exp(t log g)` |
| `sqrtm` | `(..., 4, 4) → (..., 4, 4)` | geodesic midpoint / square root `g^{1/2} = exp(½ log g)` |

### Internal helpers (not exported)

- [`se3/_utils.py`](se3/_utils.py) — scalar angle-coefficient helpers
  (`rodrigues_coeffs`, `jacobian_coeffs`, `jacobian_inv_coeff`, `qr_coeffs`)
  that centralise every closed-form/Taylor branch.
- [`se3/_pycondec.py`](se3/_pycondec.py) — shim that resolves the vendored or
  pip-installed `pyConDec`, exposing the `cond_jit` decorator.

---

## Mathematical definitions

Throughout, `Ω = ‖Ω‖` is the rotation angle and

```
H = hat(Ω)   (3×3 skew, the so(3) generator)
V = hat(ω)   (3×3 skew, built from the translation-screw part)
R = exp(H)   (rotation matrix)
```

Each closed form is singular as `Ω → 0`; the small-angle Taylor expansions that
the implementation switches to are listed alongside. The squared-angle thresholds
are `ANGLE_SQ_TINY = 1e-12` (coefficients that suffer only the `(1−cos)/Ω²`
cancellation) and `ANGLE_SQ_SMALL = 1e-8` (coefficients that also divide by
`sin Ω` or higher powers of `Ω`).

### Generators

`hat_map` / `vec_map` are mutually inverse. For so(3),

$$
\mathrm{hat}(\Omega)=
\begin{bmatrix} 0 & -\Omega_3 & \Omega_2 \\ \Omega_3 & 0 & -\Omega_1 \\ -\Omega_2 & \Omega_1 & 0 \end{bmatrix},
$$

and for se(3) the twist `X = [Ω, ω]` maps to the `4×4` block generator

$$
\mathrm{hat}(X)=
\begin{bmatrix} \mathrm{hat}(\Omega) & \omega \\ 0 & 0 \end{bmatrix}.
$$

`vec_map` reads the components back off: `Ω₁ = H[2,1]`, `Ω₂ = H[0,2]`,
`Ω₃ = H[1,0]`, and additionally `ω = X[0:3, 3]` for se(3).

### `exp_so3` — Rodrigues' formula

$$
R = I + s_1\,H + s_2\,H^2,
\qquad
s_1 = \frac{\sin\Omega}{\Omega},
\qquad
s_2 = \frac{1-\cos\Omega}{\Omega^2}.
$$

**Taylor (Ω → 0):**

$$
s_1 \approx 1 - \frac{\Omega^2}{6},
\qquad
s_2 \approx \frac{1}{2} - \frac{\Omega^2}{24}.
$$

(`rodrigues_coeffs`, branch at `Ω² < 1e-12`.)

### `log_so3` — inverse Rodrigues

With `w = vec(R − Rᵀ)`, `s = ‖w‖ = 2|sin Ω|`, `c = tr R − 1 = 2 cos Ω`, and
`Ω = atan2(s, c) ∈ [0, π]`, the implementation uses three branches:

- **General** (`Ω < π − 1e-6`): `Ω = (Ω / s)·w`, i.e.

$$
\Omega = \frac{\bar\Omega}{2\sin\bar\Omega}\,\mathrm{vec}(R - R^\mathsf{T}).
$$

- **Small angle** (`s < 1e-7`, `c > 0`): `Ω = f·w` with the stabilised factor

$$
f = \frac{\bar\Omega}{2\sin\bar\Omega} \approx \frac{1}{2} + \frac{\bar\Omega^2}{12}.
$$

- **Near Ω = π** (where `R − Rᵀ → 0` and the formula above is singular): recover
  the axis `n` from the symmetric part,

$$
\tfrac12\!\left(R + R^\mathsf{T}\right) = \cos\bar\Omega\,I + (1-\cos\bar\Omega)\,n\,n^\mathsf{T}
\;\Rightarrow\;
n\,n^\mathsf{T} = \frac{\tfrac12(R+R^\mathsf{T}) - \cos\bar\Omega\,I}{1-\cos\bar\Omega},
$$

extracting `n` from the largest diagonal entry (sign-stable), fixing the overall
sign against `w`, and returning `Ω = Ω̄·n`.

### `Ad_so3`

For SO(3) the adjoint coincides with the rotation, since `R hat(Ω) Rᵀ = hat(R Ω)`:

$$
\mathrm{Ad}_R = R.
$$

(Returned as a copy so callers cannot alias the input.)

### SO(3) Jacobians

Right and left Jacobians share the coefficients

$$
a = \frac{1-\cos\Omega}{\Omega^2},
\qquad
b = \frac{\Omega-\sin\Omega}{\Omega^3},
$$

and read

$$
J_L = I + a\,H + b\,H^2,
\qquad
J_R = I - a\,H + b\,H^2
\;\;\bigl(= J_L(-\Omega) = J_L^\mathsf{T} = R^\mathsf{T} J_L\bigr),
$$

equivalently `J_L = R J_R`.

**Taylor (Ω → 0):**

$$
a \approx \frac{1}{2} - \frac{\Omega^2}{24},
\qquad
b \approx \frac{1}{6} - \frac{\Omega^2}{120}.
$$

The inverses share a single coefficient

$$
c = \frac{1}{\Omega^2} - \frac{1+\cos\Omega}{2\,\Omega\sin\Omega},
$$

with

$$
J_L^{-1} = I - \tfrac12 H + c\,H^2,
\qquad
J_R^{-1} = I + \tfrac12 H + c\,H^2.
$$

**Taylor (Ω → 0):**

$$
c \approx \frac{1}{12} + \frac{\Omega^2}{720}.
$$

(`jacobian_coeffs` at `Ω² < 1e-12`; `jacobian_inv_coeff` at `Ω² < 1e-8`.)

### SE(3) coupling blocks `Q_R`, `Q_L`

These are the lower-left `3×3` blocks coupling rotation and translation in the
SE(3) Jacobians. With `H = hat(Ω)`, `V = hat(ω)`,

$$
Q_R = -\tfrac12 V
+ c_1\!\left(HV + VH - HVH\right)
- c_2\!\left(H^2V + VH^2 - 3HVH\right)
+ c_3\!\left(HVH^2 + H^2VH\right),
$$

$$
Q_L = +\tfrac12 V
+ c_1\!\left(HV + VH + HVH\right)
+ c_2\!\left(H^2V + VH^2 - 3HVH\right)
+ c_3\!\left(HVH^2 + H^2VH\right),
$$

so that `Q_L(X) = Q_R(−X)`. The shared coefficients are

$$
c_1 = \frac{\Omega - \sin\Omega}{\Omega^3},
\quad
c_2 = \frac{\Omega^2 + 2\cos\Omega - 2}{2\,\Omega^4},
\quad
c_3 = \frac{2\Omega - 3\sin\Omega + \Omega\cos\Omega}{2\,\Omega^5}.
$$

**Taylor (Ω → 0):**

$$
c_1 \approx \frac{1}{6} - \frac{\Omega^2}{120},
\quad
c_2 \approx \frac{1}{24} - \frac{\Omega^2}{720},
\quad
c_3 \approx \frac{1}{120} - \frac{\Omega^2}{2520}.
$$

(`qr_coeffs`, branch at `Ω² < 1e-8`. Note `c₁` coincides with the `b` coefficient
of the SO(3) Jacobians.)

### SE(3) Jacobians

The `6×6` Jacobians are block lower-triangular, reusing the SO(3) Jacobians on the
diagonal:

$$
J_R(X) = \begin{bmatrix} J_R(\Omega) & 0 \\ Q_R & J_R(\Omega) \end{bmatrix},
\qquad
J_L(X) = \begin{bmatrix} J_L(\Omega) & 0 \\ Q_L & J_L(\Omega) \end{bmatrix}.
$$

Their inverses follow from the closed form for an inverse of a block
lower-triangular matrix with equal diagonal blocks:

$$
J_R^{-1}(X) = \begin{bmatrix} J_R^{-1} & 0 \\ -J_R^{-1}\,Q_R\,J_R^{-1} & J_R^{-1} \end{bmatrix},
\qquad
J_L^{-1}(X) = \begin{bmatrix} J_L^{-1} & 0 \\ -J_L^{-1}\,Q_L\,J_L^{-1} & J_L^{-1} \end{bmatrix}.
$$

The dispatchers `Jr`, `Jl`, `Jr_inv`, `Jl_inv` select the SO(3) form for a
last-axis of 3 and the SE(3) form for a last-axis of 6.

### SE(3) exponential / logarithm

$$
\exp(\mathrm{hat}\,X) = g =
\begin{bmatrix} R & J_L(\Omega)\,\omega \\ 0 & 1 \end{bmatrix},
\qquad R = \exp(\mathrm{hat}\,\Omega),
$$

$$
\log g = X = [\Omega, \omega],
\qquad \Omega = \log R,
\quad \omega = J_L(\Omega)^{-1}\,r.
$$

The small-angle behaviour is inherited entirely from `exp_so3`, `log_so3`,
`Jl_so3` and `Jl_inv_so3`.

### Group operations

$$
g_1 g_2 \;(\text{matrix product}),
\qquad
g^{-1} = \begin{bmatrix} R^\mathsf{T} & -R^\mathsf{T} r \\ 0 & 1 \end{bmatrix},
$$

$$
\mathrm{relative}(g_a, g_b) = g_a^{-1} g_b,
\qquad
\mathrm{act}(g, p) = R\,p + r,
$$

with `from_Rr` / `to_Rr` packing and unpacking the `(R, r)` blocks.

### Adjoints

$$
\mathrm{Ad}_g = \begin{bmatrix} R & 0 \\ \mathrm{hat}(r)\,R & R \end{bmatrix},
\qquad g\,\mathrm{hat}(X)\,g^{-1} = \mathrm{hat}(\mathrm{Ad}_g X),
$$

$$
\mathrm{Ad}_{g^{-1}} = \begin{bmatrix} R^\mathsf{T} & 0 \\ -\,\mathrm{hat}(R^\mathsf{T} r)\,R^\mathsf{T} & R^\mathsf{T} \end{bmatrix},
$$

$$
\mathrm{ad}_X = \begin{bmatrix} \mathrm{hat}(\Omega) & 0 \\ \mathrm{hat}(\omega) & \mathrm{hat}(\Omega) \end{bmatrix},
\qquad \mathrm{vec}\!\left([\mathrm{hat}\,X_1, \mathrm{hat}\,X_2]\right) = \mathrm{ad}_{X_1} X_2.
$$

`Ad_inv` is built directly from the blocks of `g` (without forming `g⁻¹` first).

### Geodesic interpolation

The one-parameter subgroup through `g` is `gᵗ = exp(t log g)`, the constant-screw
geodesic from the identity (`t = 0`) to `g` (`t = 1`):

$$
\mathrm{power}(g, t) = \exp\!\left(t \log g\right),
\qquad
\mathrm{sqrtm}(g) = g^{1/2} = \exp\!\left(\tfrac12 \log g\right),
$$

with `sqrtm(g) @ sqrtm(g) == g` for `g` inside the exp/log domain.

---

## Implementation notes

- **Batching pattern.** Functions whose batched form would otherwise be
  self-recursive split into a non-recursive single-element core (`_*_single`)
  plus a thin wrapper that flattens the leading axes, loops the core, and
  reshapes back. The wrapper never calls itself: numba's `cache=True` miscompiles
  self-recursive functions and **segfaults on cache reload**. Inputs are passed
  through `np.ascontiguousarray(...)` before `reshape(-1, …)` because numba's
  `reshape` rejects non-contiguous arrays (e.g. a sliced twist `X[..., :3]`).
- **Scalar coefficient helpers.** The angle-dependent series coefficients live in
  [`se3/_utils.py`](se3/_utils.py) and take the *squared* angle `Ω²`, so the
  closed-form/Taylor branch is written once and reused across `so3.py`,
  `jacobians.py` and `se3.py`.
- **Conditional JIT.** The `@cond_jit` decorator (from the vendored
  [`pyConDec`](se3/pyConDec/)) enables numba when it is installed and is a no-op
  otherwise, so the package has no hard numba dependency. The first run compiles
  and caches every kernel (~60–90 s cold); later runs reload from disk in a couple
  of seconds.

See [`docs/conventions.md`](docs/conventions.md) for the full development
convention and [`docs/functions.md`](docs/functions.md) for the
manuscript-cross-referenced function inventory. The underlying derivations are in
[`theory/App_SE3.tex`](theory/App_SE3.tex).

---

## Testing

```bash
pip install ".[test]"   # or: pip install ".[numba,test]"
pytest
```

The suite under [`tests/`](tests/) covers the generators, SO(3)/SE(3) exp/log
round-trips (including the near-`π` branch of `log_so3`), the Jacobians and their
inverses, the adjoints, and the interpolation routines. The first run is slow
because numba compiles and caches the kernels; subsequent runs are fast.

---

## References

- Closed forms and conventions: [`theory/App_SE3.tex`](theory/App_SE3.tex)
  (SO(3)/SE(3) appendix of the accompanying manuscript).
- The SE(3) Jacobian coupling block `Q` follows the standard
  Barfoot/Solà form; see *State Estimation for Robotics* (Barfoot) and *A
  micro Lie theory for state estimation in robotics* (Solà, Deray, Atchuthan).

---

## License

GNU General Public License v2 or later (GPLv2+). See [`LICENSE`](LICENSE).
