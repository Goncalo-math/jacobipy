# JacobiPy

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python library for **Jacobi** and **Poisson** Hamiltonian systems, built on
[SymPy](https://www.sympy.org), [NumPy](https://numpy.org) and
[SciPy](https://scipy.org). It has two parts:

1. **Symbolic calculus** on Jacobi/Poisson manifolds in local coordinates:
   structure checks, brackets, Hamiltonian vector fields, Casimir functions
   and Poissonization.
2. **Geometric integrators** (Poisson/Jacobi Hamiltonian Integrators, PHI/JHI)
   based on symplectic bi-realizations and truncated Hamilton–Jacobi
   generating functions.

A Jacobi structure is a pair `(Λ, E)` formed by a bivector field `Λ` and a
vector field `E` whose bracket

```
{f, g} = Λ(df, dg) + f E(g) − g E(f)
```

satisfies the Jacobi identity. When `E = 0` this is a Poisson structure.
`Λ` is represented as a skew-symmetric SymPy matrix and `E` as a column vector.

## Why Jacobi integrators?

For a Jacobi Hamiltonian system the Hamiltonian is generally **not** conserved:

```
X_H(H) = −H E(H).
```

A good method should therefore reproduce this variation, not suppress it.
The idea behind JHI is to *Poissonize* the system: on `J × ℝ×` with
coordinate `t`, the lifted Hamiltonian `Ĥ = tH` **is** conserved by a
homogeneous Poisson flow, and the variation of `H` is encoded in the evolution
of `t`. The integrator is built on the lifted system and descends to a Jacobi
map on `J`:

```
Jacobi (Λ, E, H)  →  Poissonization (Π, Ĥ = tH)  →  homogeneous bi-realization (α, β)
      →  truncated generating function S^(k) = Σ h^j S_j  →  step: x_n ↦ x_{n+1}
```

One step of the method of order `k`:

1. solve `α(y_n, Σ_j h^j ∇S_j(y_n)) = x_n` for `y_n` (implicit equation);
2. update `x_{n+1} = β(y_n, Σ_j h^j ∇S_j(y_n))`.

Here `S_1 = Ĥ`, and `S_j` is obtained from the recursion in Oscar's paper. The method preserves the Poisson structure and the Casimir functions
exactly. It preserves the level sets of the lifted Hamiltonian `Ĥ` up to the
order of the method.

## Installation

```bash
git clone https://github.com/Goncalo-math/jacobipy.git
cd jacobipy
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -e .
```

Test dependencies: `pip install -e ".[dev]"`.

## Package layout

| Module | Contents |
|---|---|
| `jacobipy.jacobi` | `jacobi` and `poisson` classes (symbolic calculus) |
| `jacobipy.examples` | ready-made structures |
| `jacobipy.phi_integrator` | `PHIntegrator`: numerical integrator |

## Symbolic calculus

| `jacobi` class | `poisson` class (subclass, `E = 0`) |
|---|---|
| `is_jacobi` | `is_poisson` |
| `sharp_Lambda` | `sharp_Pi` |
| `sharp_E` | `Pi` (property) |
| `bracket` | `bracket` |
| `hamiltonian_vf` | `hamiltonian_vf` |
| `is_Casimir` | `is_Casimir` |
| `poissonization` | `poissonization` |

> **Remark.** `is_jacobi`, `is_poisson` and `is_Casimir` need to decide whether
> a symbolic expression is identically zero. They rely on `sympy.simplify`, so
> they are limited by the usual theoretical and practical constraints of
> symbolic zero-testing.

### Conventions

For a Jacobi structure `(Λ, E)` in coordinates `x = (x¹, …, xⁿ)`:

* **Bracket:** `{f, g} = Σ Λⁱʲ ∂ᵢf ∂ⱼg + f E(g) − g E(f)`.
* **Jacobi conditions:**

  ```
  Σ_cyc Λⁱᵃ ∂ₐΛʲᵏ + (E ∧ Λ)ⁱʲᵏ = 0      and      L_E Λ = [E, Λ] = 0.
  ```

* **Hamiltonian vector field:** `X_H = Λ^#(dH) − H E`, with `Λ^#(α) = Λ · α`.
  In the Poisson case, `X_H(f) = {f, H}`.
* **Casimir function:** `{C, g} = 0` for all `g`, equivalently
  `Λ^#(dC) = C E` and `E(C) = 0`.
* **Poissonization:** the Poisson structure on `M × ℝ×` (new coordinate `t`)
  given by `Π = (1/t) Λ + ∂ₜ ∧ E`, with lifted Hamiltonian `Ĥ = tH`.

### Quick start

```python
>>> import sympy as sp
>>> from jacobipy.jacobi import jacobi, poisson
>>> from jacobipy.examples import symplectic, Rigid_Body, contact

>>> P = symplectic(1)                  # canonical structure on R^2
>>> q1, p1 = P.coords
>>> P.is_poisson()
True
>>> P.hamiltonian_vf(p1**2 / 2 + q1**2 / 2)
Matrix([
[ p1],
[-q1]])

>>> J = contact(1)                     # contact structure on R^3
>>> J.is_jacobi()
True
>>> J.poissonization().is_poisson()    # Poisson structure on R^3 x R_+
True
```

Custom structures and diagnostics:

```python
>>> x, y = sp.symbols("x y")
>>> Lam = sp.Matrix([[0, x**2 + y**2], [-(x**2 + y**2), 0]])
>>> E = sp.Matrix([-2 * y, 2 * x])
>>> J = jacobi(dim=2, Lambda=Lam, E=E, coords=[x, y])
>>> J.is_jacobi()
True

>>> bad = jacobi(2, sp.Matrix([[1, 0], [0, 0]]), sp.zeros(2, 1), [x, y])
>>> bad.is_jacobi(return_reason=True)
(False, 'Lambda is not skew-symmetric: Lambda[0, 0] + Lambda[0, 0] != 0')
```

## Numerical integration

`PHIntegrator` works on the **Poissonized** (homogeneous Poisson) system. For a
Jacobi system, pass the coordinates `(x, t)` and the lifted Hamiltonian
`Ĥ = tH`.

```python
PHIntegrator(coords, mom_coords, S, alpha, beta)
```

| Argument | Meaning |
|---|---|
| `coords` | coordinates `x` of the Poissonized manifold, e.g. `(q, p, z, t)` |
| `mom_coords` | cotangent coordinates `ξ`, one per coordinate |
| `S` | list `[S_1, …, S_k]`; the order of the method is `len(S)` |
| `alpha` | source map `α(x, ξ)` |
| `beta` | target map `β(x, ξ)` (Karasev type: `β(x, ξ) = α(x, −ξ)`) |

```python
times, traj = integrator.integrate(x0, tspan, h,
                                   epsilon_value=0.1,
                                   use_jacobian=True, tol=1e-12)
```

The implicit equation is solved with `scipy.optimize.root`, with an analytic
Jacobian generated symbolically (`use_jacobian=True`). All symbolic
expressions are lambdified once, before the time loop.

> **Time rescaling.** `h` is the step in the rescaled time `s = t/epsilon_value`.
> The physical step is `h * epsilon_value`. The symbol `epsilon` is also substituted in `S`, `alpha`
> and `beta`, which is how approximate bi-realizations (Cabrera–de Diego–Vaquero)
> are parameterized.

### Example: damped oscillator (first-order JHI)

Contact structure on `R^3`, `H = p²/2 + q²/2 + γz`, exact bi-realization
from the thesis (eq. 4.5):

```python
import sympy as sp
from jacobipy.phi_integrator import PHIntegrator

q, p, z, t = sp.symbols("q p z t")
xq, xp, xz, xt = sp.symbols("xi_q xi_p xi_z xi_t")
gamma = -0.05

H = p**2 / 2 + q**2 / 2 + gamma * z
S1 = t * H                                   # lifted Hamiltonian

alpha = [q - xp / (2 * t),
         (t * p + xq / 2) / (t - xz / 2),
         z + xt / 2 - p * xp / (2 * t),
         t - xz / 2]
beta = [a.subs({xq: -xq, xp: -xp, xz: -xz, xt: -xt}, simultaneous=True)
        for a in alpha]

jhi = PHIntegrator(coords=[q, p, z, t], mom_coords=[xq, xp, xz, xt],
                   S=[S1], alpha=alpha, beta=beta)

times, traj = jhi.integrate(x0=[1.0, 0.0, 0.0, 1.0],   # (q, p, z, t=1)
                            tspan=(0, 10), h=0.2, epsilon_value=1.0)
```

The Jacobi trajectory is `traj[:, :-1]`. The last column is the homogeneous
variable `t`. To monitor energy, track the conserved lifted Hamiltonian
`Ĥ = tH` rather than `H`.

Higher-order methods just add coefficients: `S=[S1, S2, S3]`. In the examples
of the thesis, a method with `S_1` only converges with observed order 2 and
one with `S_1, S_3` with observed order 4 (superconvergence, Karasev-type
bi-realizations).

## Examples module

`jacobipy.examples` contains ready-made structures:

| Function | Returns |
|---|---|
| `symplectic(n)` | canonical symplectic structure on ℝ²ⁿ (`poisson`) |
| `Lotka_Volterra(n, A)` | Lotka–Volterra Poisson structure `Πᵢⱼ = Aᵢⱼ xᵢ xⱼ` (`poisson`) |
| `Rigid_Body()` | rigid body Poisson structure on ℝ³ (`poisson`) |
| `contact(n)` | contact Jacobi structure on ℝ²ⁿ⁺¹, `E = −∂_z` (`jacobi`) |
| `jacobi_two_dimensional()` | a Jacobi structure on ℝ² |
| `jacobi_three_dimensional()` | a Jacobi structure on ℝ³ |
| `jacobi_four_dimensional()` | a Jacobi structure on ℝ⁴ |
| `jacobi_Lotka_Volterra(a, d, f, Gamma=0)` | Jacobi structure of Lotka–Volterra type on ℝ² |
| `jacobi_Rigid_Body(a, d)` | Jacobi structure of rigid body type on ℝ³ (`a₁+a₂+a₃ = 0`) |


## Bugs & contributions

Issue tracker: <https://github.com/Goncalo-math/jacobipy/issues>. Pull
requests are welcome.

## References

* G. I. Oliveira, *Geometric Integrators for Jacobi Hamiltonian Systems*,
  PhD thesis, UC|UP Joint PhD Program in Mathematics, 2026.
* A. Araújo, G. I. Oliveira, J. N. Mestre, *Jacobi Hamiltonian Integrators*,
  J. Geom. Phys. 231 (2027)
* A. Araújo, G. I. Oliveira, J. N. Mestre, *Jacobi Hamiltonian Integrators:
  construction and applications*, arXiv:2601.20799.
* O. Cosserat, *Symplectic groupoids for Poisson integrators*, J. Geom. Phys.
  186 (2023).
* A. Cabrera, D. Martín de Diego, M. Vaquero, *Approximating symplectic
  realizations*, arXiv:2409.04342.

## Licence

[MIT licence](LICENSE).

## Authors

* Gonçalo Oliveira — [@Goncalo-math](https://github.com/Goncalo-math)

## Citation

See [`CITATION.cff`](CITATION.cff), or use GitHub's “Cite this repository”.
