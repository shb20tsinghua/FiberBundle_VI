# Fixed-Point Bundle Method for Variational Inequalities and Game Equilibria

[![PyPI version](https://img.shields.io/pypi/v/fiberbundle-vi.svg)](https://pypi.org/project/fiberbundle-vi/)
[![arXiv 2606.00778](https://img.shields.io/badge/arXiv-2606.00778-b31b1b)](https://arxiv.org/abs/2606.00778)
[![arXiv 2609.16158](https://img.shields.io/badge/arXiv-2609.16158-b31b1b)](https://arxiv.org/abs/2609.16158)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shb20tsinghua/FiberBundle_VI/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/LICENSE)

Reference implementation of the *fixed-point bundle* predictor–corrector path-following method:

- A general-purpose solver for variational inequalities on the product of simplices, $\mathrm{VI}(F,\Delta_n^m)$, including the Nash equilibrium problem of $m$-player $n$-action general-sum games.
- The method requires no monotonicity or other structural assumptions: it performs path-following on a fiber bundle from an arbitrary starting point, detects and avoids singularities, and guarantees global linear convergence.
- The solver supports derivative-free mode, which requires only a value function `value(x) -> F`, and derivative-based mode, which additionally requires an operator Jacobian function `Jaco(x) -> JF`.

**Contents:** [Overview](#overview) · [Performance](#performance) · [Installation](#installation) · [Quick start](#quick-start) · [Solver API](#solver-api) · [What's in the package](#whats-in-the-package) · [Repository guide](#repository-guide) · [Experiments on VIs and Games](#experiments-on-vis-and-games) · [Experiments on Minimization Benchmarks](#experiments-on-minimization-benchmarks) · [Citation](#citation) · [License](#license)

## Overview

The solver accompanies two papers:

| #   | Paper                                                                                                                                                                                                                | Implementation                                                                      |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 1   | *A path-following framework on fiber bundle for variational inequalities* — [arXiv:2606.00778](https://arxiv.org/abs/2606.00778), [Optimization Online](https://optimization-online.org/?p=34972)                    | `fiberbundle_vi/fpbvi_solver.py` — `fpbvi_solve`, simplex case $m = 1$              |
| 2   | *The fixed-point bundle method over product-of-simplex domains arising from game equilibria* — [arXiv:2609.16158](https://arxiv.org/abs/2609.16158), [Optimization Online](https://optimization-online.org/?p=36751) | `fiberbundle_vi/fpbvi_solver.py` — `fpbvi_solve`, product-of-simplex case $m \ge 1$ |

Applications of the solver:

- Variational inequalities provide a general framework for finding equilibria of vector fields. An equilibrium can occur where the vector field vanishes or, under constraints, where the field points outward at the boundary, so that no further movement in that direction is possible. This framework also captures fixed points of continuous maps on compact convex sets and, in particular, Nash equilibria in game theory.
- The solver acts directly on products of simplices, $\Delta_n^m$. Variational inequalities on general polytopes or compact convex sets can be brought into this form by a suitable transformation, applied in user-defined preprocessing.

## Performance

The solver is tested on two experiment families:

- **VIs and games:** 36,000 highly nonlinear instances with dimensions `(m, n)` up to `(1, 1024)`, or from `(2, 128)` to `(128, 2)`, in both derivative-free and derivative-based modes, with the `gap_tol = 1e-5` target met on every instance.
- **Minimization benchmarks:** against SciPy's `trust-constr` on 26 dimensions × 6 classical problems × 10 starts. `fpbvi_solve` solves 100% of runs at both `gap_tol = 1e-5` and `1e-8`; `trust-constr` solves 95.6% and 65.7%. `fpbvi_solve` is also about 3.9× and 5.9× faster in median.

<p align="center">
  <img src="https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/overview1.png" width="49%">
  <img src="https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/overview2.png" width="49%">
</p>
<p align="center"><em>Illustration of linear convergence. Each figure is produced by a configured run in <code>main.py</code>.</em></p>

The per-instance tables behind these numbers are in [Experiments on VIs and Games](#experiments-on-vis-and-games) and [Experiments on Minimization Benchmarks](#experiments-on-minimization-benchmarks).

## Installation

```bash
pip install fiberbundle-vi
# Or,
# pip install fiberbundle_vi
```

This installs the package `fiberbundle_vi`, which only contains the Python files in `src`; see [What's in the package](#whats-in-the-package). Python ≥ 3.10, NumPy ≥ 2.2 and SciPy ≥ 1.15 are installed automatically.

## Try the Colab notebook without installation

A self-contained Colab notebook builds one operator on $\Delta_n^m$ with arbitrary `m, n`, solves it with `fpbvi_solve`, and plots the convergence trace.
It can use the custom operator, `nn_F`, `payoff_F`, or `grad_F`, optionally in derivative-free mode.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shb20tsinghua/FiberBundle_VI/blob/main/examples/quickstart.ipynb)

## Quick start

`fpbvi_solve` is the only user entrance point in the solver.
It needs a value function `value(x) -> F` and, for derivative-based mode, a separate Jacobian function `Jaco(x) -> JF`.

```python
import numpy as np
from fiberbundle_vi import fpbvi_solve


class CustomOperator:
    """F(x) = b + A x + x**2 / 2, with x flattened internally."""

    def __init__(self, A, b):
        self.A, self.b = A, b

    def value(self, x):  # derivative-free mode
        flat = x.ravel()
        return (self.b + self.A @ flat + 0.5 * flat**2).reshape(x.shape)

    def Jaco(self, x):  # derivative-based mode
        jacobian = self.A.copy()
        jacobian[np.diag_indices_from(jacobian)] += x.ravel()
        return jacobian.reshape(x.shape + x.shape)


m, n = 2, 8
rng = np.random.default_rng(0)
operator = CustomOperator(
    rng.standard_normal((m * n, m * n)),
    rng.standard_normal(m * n),
)
pi0 = rng.dirichlet(np.ones(n), size=m)  # interior starting point, shape (m, n)

solution, info = fpbvi_solve(operator.value, pi0, jac=None)          # derivative-free
solution, info = fpbvi_solve(operator.value, pi0, jac=operator.Jaco)  # derivative-based
```

## Solver API

```python
from fiberbundle_vi import fpbvi_solve

solution, info = fpbvi_solve(
    oper, pi0, jac=None, gap_tol=1e-5,
    corrector="auto", maxnit=5000,
    verbose=False, print_preci=6,
)
```

### `fpbvi_solve(...)` parameters

| Parameter     | Default  | Meaning                                                                                                                                                                                                                                                |
| ------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `oper`        | required | The operator function. Expected ``value_Jaco(x) -> (F, JF)`` for ``jac=True``, and ``value(x) -> F`` for ``jac=False``, ``jac=None``, or a callable ``jac``.                                                                                           |
| `pi0`         | required | Starting point: array of shape `(m, n)` or `(n,)` in the interior of $\Delta_n^m$ or $\Delta_n$.                                                                                                                                                       |
| `jac`         | `None`   | How to obtain the Jacobian. `True`: `oper` returns `(F, JF)`. `None` or `False`: derivative-free mode, the Jacobian is approximated internally with Broyden updates. Callable: `oper(x)` returns the function value and `jac(x)` returns the Jacobian. |
| `gap_tol`     | `1e-5`   | Required precision. The solver stops when `max_i gap_i(π) ≤ gap_tol`, where `gap_i(π) = π_i^T F_i(π) − min_a F_{i,a}(π)`.                                                                                                                              |
| `corrector`   | `'auto'` | Corrector to use. `'kkt'` uses the corrector derived from the perturbed KKT conditions and `'barr'` uses the corrector derived from the barrier problem. `'auto'` (default) switches between the two automatically.                                    |
| `maxnit`      | `5000`   | Maximum total number of predictor–corrector iterations.                                                                                                                                                                                                |
| `verbose`     | `False`  | If `True`, print the iteration trace to stdout; `False` (the default) prints nothing.                                                                                                                                                                  |
| `print_preci` | `6`      | Number of decimal places in the printed trace.                                                                                                                                                                                                         |

### Return value

`fpbvi_solve` returns `(solution, info)`:

|            | Meaning                                                                                         |
| ---------- | ----------------------------------------------------------------------------------------------- |
| `solution` | Array of shape `(m, n)` or `(n,)` in $\Delta_n^m$ or $\Delta_n$, or `None` if the solver fails. |
| `info[0]`  | `nit` — total number of predictor–corrector iterations.                                         |
| `info[1]`  | Final gap: $\max_i \mathrm{gap}_i(\pi)$.                                                        |
| `info[2]`  | `barrier_sum` — final barrier-parameter sum, $\sum_i \mathbf{1}^\top\tau_i$.                    |
| `info[3]`  | `G_norm` — norm of the fixed-point bundle equation residual.                                    |
| `info[4]`  | `avoid_n` — number of singularity-avoidance steps.                                              |

When `verbose=True`, the solver prints a header followed by one row per predictor–corrector iteration to stdout. The columns are `nit | gap | barrier_sum | G_norm | d_sign | ratio | accept | eta | tan | avoid_n`.

## What's in the package

`pip install fiberbundle-vi` installs exactly three modules:

| Module                              | Contents                                                                                                                                                                            |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fiberbundle_vi/__init__.py`        | Exports `fpbvi_solve` and `__version__`.                                                                                                                                            |
| `fiberbundle_vi/fpbvi_solver.py`    | The solver.                                                                                                                                                                         |
| `fiberbundle_vi/find_root_scipy.py` | Bit-identical reimplementation of `scipy.optimize.elementwise.find_root`, used because it is faster than calling the SciPy function. See the SciPy documentation for the algorithm. |

Everything else — `main.py`, `builtin_models.py`, `benchmarks/`, `tests/`, `data/`, `docs/`, `examples/` — lives only in the [GitHub repository](https://github.com/shb20tsinghua/FiberBundle_VI).

## Repository guide

### Repository structure

| Path                         | Description                                                                                                                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `main.py`                    | Experiment driver: construct and solve an instance, printing and plotting the iteration trace.                                                                                                                |
| `builtin_models.py`          | Built-in operator models `nn_F`, `payoff_F`, `grad_F`.                                                                                                                                                        |
| `src/fiberbundle_vi/`        | `fiberbundle-vi` package source files.                                                                                                                                                                        |
| `tests/test_fpbvi_solver.py` | Self-contained pytest suite for input validation, the bundle Jacobian, both correctors and the stopping rules.                                                                                                |
| `benchmarks/`                | Benchmarks with `trust-constr` on minimization with product-of-simplex constraints; see [Experiments on Minimization Benchmarks](#experiments-on-minimization-benchmarks).                                    |
| `data/`                      | Per-instance experiment logs of the three experiment families on general VIs (180 log files, 36,000 results); see [data/README.md](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/data/README.md). |
| `examples/quickstart.ipynb`  | Notebook for the Colab quickstart.                                                                                                                                                                            |

### Built-in operator models

`builtin_models.py` provides three model classes. `nn_F` and `payoff_F` are the random operators used in the paper experiments; they expose `value(x) -> F` and `value_Jaco(x) -> (F, JF)`. `grad_F` wraps the classical minimization benchmark problems and exposes `fun(z)`, `grad(z)` and `hess(z)`.

These models live in the repository, not in the pip package (`pip install fiberbundle-vi` installs the solver only).

#### `nn_F` — neural-network operator

```python
nn_F(seed, layer_widths, activation)
```

A fully connected network with widths `layer_widths = [dim, *hidden_layers, dim]` and activation `0 = tanh`, `1 = sigmoid`, `2 = linear`. Weights use the rescaled Xavier normal distribution, which keeps the tanh activations out of saturation; biases are drawn from $N(0, 10^{-4})$. For a VI on $\Delta_n^m$, `dim = m*n` (use `m = 1` for $\Delta_n$). The input may be a 1-D vector of length `dim` or a 2-D array of shape `(m, n)`; a 2-D input is flattened internally, and the result is reshaped to the input shape before returning.

```python
from builtin_models import nn_F

network = nn_F(0, [256, 256, 256], 0)  # activation 0 = tanh
value, jacobian = network.value_Jaco(x)
```

#### `payoff_F` — payoff-tensor operator

```python
payoff_F(seed, m, n, r)
```

The VI operator of a finite normal-form game with `m` players and `n` actions, represented by the gradient of a low-rank CP (canonical
polyadic) payoff function

$$f_i(\pi)=\sum_{r=1}^{R}\prod_{j=1}^{m}\left(U_{r,i,j}\,\pi_j\right),
\qquad
F_i(\pi)=\nabla_{\pi_i} f_i(\pi), \qquad \pi_i\in\Delta_n ,$$

reducing the storage from $n^m$ to $Rmn$. The entries of $U\in\mathbb{R}^{R\times m\times n\times m}$ are drawn from $N(1, 1/m)$; `rank = m*n` is the setting used in the experiments. The operator is defined on the product domain $\Delta_n^m$, with `m = 1` for $\Delta_n$.

```python
from builtin_models import payoff_F

payoff = payoff_F(0, 16, 16, 256)  # m = 16, n = 16, CP rank R = 256
value, jacobian = payoff.value_Jaco(x)
```

#### `grad_F` — gradient-field operator

```python
grad_F(name, dim)
```

The VI operator of classical minimization benchmark problems with product-of-simplex constraints

$$\min_{\pi} f({\rm flatten}(\pi))
\quad\text{subject to}\quad
\sum_a \pi_{i,a}=1,\ \pi_{i,a}\ge 0
\quad (i=1,\dots,m) .$$

`name` selects one of `rosenbrock`, `dixon_price`, `zakharov`, `quadratic`, `styblinski_tang` or `rastrigin`; `dim = m*n` is the flat dimension (use `m = 1` for $\Delta_n$). The input may be a 1-D vector of length `dim` or a 2-D array of shape `(m, n)`; a 2-D input is flattened internally, and the result is reshaped to the input shape before returning.

```python
from builtin_models import grad_F

model = grad_F("zakharov", 10)
value = model.fun(x)       # scalar objective, not used by fpbvi_solve
gradient = model.grad(x)   # operator for VI
hessian = model.hess(x)    # Jacobian in shape x.shape + x.shape
```

### Run the configured experiment

`main.py` builds one operator and calls `fpbvi_solve`. Configure the run by editing the constants at the top of `main.py`. Then run:

```bash
python main.py
```

The default is a payoff-tensor game with `m = n = 16`, `R = 256` and seed `0` in derivative-free mode. It prints the iteration trace and one result line such as:

```text
|  0  |True   |  246  |9.583179e-06|1.417575e-04|8.330841e-11|   0   |
```

The main settings are:

| Constant       | Explanation and associated settings                                                                                                                                                                                                                 |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEED`         | Seed for the operator parameters and the random Dirichlet starting point.                                                                                                                                                                           |
| `DIMENSION`    | Dimension `(m, n)` of the product-of-simplex domain.                                                                                                                                                                                                |
| `MODEL_NN`     | Neural-network operator. The network has widths `[m*n, *HIDDEN_LAYERS, m*n]`; configure `HIDDEN_LAYERS` (default `[m*n]`). Example: `MODEL = MODEL_NN; HIDDEN_LAYERS = [256, 128]`.                                                                 |
| `MODEL_PAYOFF` | Payoff-tensor operator. The payoff tensor has `m` players, `n` actions and CP rank `RANK` (default `m*n`). Example: `MODEL = MODEL_PAYOFF; RANK = 256`.                                                                                             |
| `MODEL_GRAD`   | Gradient-field operator. Select the field with `GRAD_PROBLEM` (default `"rosenbrock"`); options are `rosenbrock`, `dixon_price`, `zakharov`, `quadratic`, `styblinski_tang`, `rastrigin`. Example: `MODEL = MODEL_GRAD; GRAD_PROBLEM = "zakharov"`. |
| `PLOT`         | Set `PLOT = True` to plot the iteration trace. The figure is written to `PLOT_OUTPUT` (default `docs/overview.png`).                                                                                                                                |

### Experiment data

`data/` holds the per-instance logs of the three experiment families on general VIs: 180 log files, 36,000 results. See [data/README.md](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/data/README.md) for the layout and reading instructions.

## Experiments on VIs and Games

The headline experiments use the single-level `fpbvi_solve` iteration in derivative-free mode. Each iteration is one predictor step plus one corrector step, with accept/reject step-size adaptation. Unlike the classical two-level iteration, there is no inner corrector subiteration loop.

The single-level derivative-based implementation and the two-level derivative-based implementation are also included in the experiments.
The two-level derivative-based runs are based on release v0.1.0. The single-level derivative-based and single-level derivative-free runs are based on release v0.2.0, and the latest release has strictly better performance.
See [data/README.md](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/data/README.md) for the 36,000 per-instance results of the entire experiment.

All settings use `gap_tol = 1e-5`, 200 instances per setting (seeds `0 ... 199`), and the algorithm converged on every instance. Tables 1 and 2 report the mean and median iteration counts as `int(mean(nit)) / int(median(nit))`.

### $\mathrm{VI}(F,\Delta_n)$ — simplex case (`m = 1`)

- **Operator:** tanh network, Xavier normal initialization, architecture `[n, n, n]` with `n` from 2 to 1024, and `[256]*d` with depth `d` from 2 to 8.
- **Starting point:** random in $\Delta_n$ (shape `(1, n)`).
- **Precision:** `gap_tol = 1e-5`, i.e. $\mathrm{gap}(\sigma)\le 1\text{e-}5$.
- **Correctors:** both the KKT corrector and the barrier corrector.
- **Derivative-free:** `jac=False`.
- **Instances:** 200 per setting, 6400 in total. The algorithm converged on every instance.

**Table 1.** Iteration counts (mean / median) solving $\mathrm{VI}(F,\Delta_n)$ with the single-level derivative-free iteration.

| Architecture | `n` or `d` | KKT       | Barrier   |
| ------------ | ---------- | --------- | --------- |
| `[n, n, n]`  | 2          | 163 / 166 | 163 / 166 |
| `[n, n, n]`  | 4          | 171 / 171 | 171 / 171 |
| `[n, n, n]`  | 8          | 179 / 173 | 176 / 173 |
| `[n, n, n]`  | 16         | 176 / 174 | 176 / 174 |
| `[n, n, n]`  | 32         | 181 / 176 | 181 / 175 |
| `[n, n, n]`  | 64         | 192 / 185 | 203 / 185 |
| `[n, n, n]`  | 128        | 219 / 208 | 221 / 208 |
| `[n, n, n]`  | 256        | 272 / 250 | 273 / 252 |
| `[n, n, n]`  | 512        | 359 / 337 | 349 / 322 |
| `[n, n, n]`  | 1024       | 606 / 557 | 443 / 400 |
| `[256]*d`    | 2          | 294 / 264 | 298 / 267 |
| `[256]*d`    | 3          | 272 / 250 | 273 / 252 |
| `[256]*d`    | 4          | 268 / 250 | 276 / 253 |
| `[256]*d`    | 5          | 263 / 248 | 265 / 248 |
| `[256]*d`    | 6          | 255 / 243 | 258 / 246 |
| `[256]*d`    | 7          | 259 / 240 | 259 / 243 |
| `[256]*d`    | 8          | 253 / 242 | 255 / 242 |

For the tanh network with Xavier normal initialization, the function complexity actually *decreases*
as the depth increases, which is why the iteration count generally falls with `d`.

When the dimension is large, the KKT corrector needs more iterations than the barrier corrector, because its barrier residual contains a `1/pi_i` term that can overflow when some `pi_i[a]` is small; this becomes more likely as `n` grows.

### $\mathrm{VI}(F,\Delta_n^m)$ — product-of-simplex case (`m > 1`)

- **Operators:**
  - *Neural-network model:* tanh network with architecture `[mn, mn, mn]`, Xavier normal initialization.
  - *Payoff-tensor model:* low-rank CP payoff with `R = mn`, `U ~ N(1, 1/m)`.
- **Starting point:** random in $\Delta_n^m$ (shape `(m, n)`).
- **Precision:** `gap_tol = 1e-5`, i.e. $\mathrm{gap}_i(\pi)\le 1\text{e-}5$ for every player.
- **Corrector:** barrier corrector only (`corrector="barr"`).
- **Derivative-free:** `jac=False`.
- **Dimensions:** fixed player number `m = 8` with action number `n` from 2 to 32; fixed action number `n = 8` with player number `m` from 2 to 32; fixed total dimension `mn = 256` with `(m, n)` from `(2, 128)` to `(128, 2)`.
- **Instances:** 200 per setting, 5600 in total. The algorithm converged on every instance.

**Table 2.** Iteration counts (mean / median) solving $\mathrm{VI}(F,\Delta_n^m)$ with the single-level derivative-free iteration.

| `m`, `n` | NN        | Payoff    |
| -------- | --------- | --------- |
| 8,2      | 175 / 173 | 173 / 173 |
| 8,4      | 181 / 176 | 179 / 174 |
| 8,8      | 198 / 188 | 187 / 178 |
| 8,16     | 251 / 228 | 210 / 201 |
| 8,32     | 409 / 342 | 310 / 289 |
| 2,8      | 176 / 174 | 174 / 174 |
| 4,8      | 181 / 175 | 178 / 174 |
| 8,8      | 198 / 188 | 187 / 178 |
| 16,8     | 264 / 235 | 218 / 203 |
| 32,8     | 494 / 427 | 374 / 333 |
| 2,128    | 320 / 280 | 271 / 266 |
| 4,64     | 371 / 313 | 283 / 270 |
| 8,32     | 409 / 342 | 310 / 289 |
| 16,16    | 469 / 386 | 344 / 314 |
| 32,8     | 494 / 427 | 374 / 333 |
| 64,4     | 438 / 393 | 369 / 339 |
| 128,2    | 297 / 248 | 251 / 225 |

Solving with the payoff operator is significantly easier than with the neural-network operator:
networks produce stronger nonlinearity and a more twisted singular manifold.

### Cost per Iteration

The cost of a run can be estimated as `CPU time ≈ nit × c`, where `c` is the average CPU time per
solver iteration. The figure below gives `c` for both problem families. The values are measured with `gap_tol=1e-5`.

![Average CPU time per solver iteration](https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/cpu_per_iteration.png)

In the left panel (simplex VI with the neural-network operator), `c` grows smoothly with the
dimension `n` for both correctors; the barrier corrector is slightly more expensive because it solves
a scalar root per iteration. In the right panel (product-of-simplex VI with the barrier corrector), the total
dimension is fixed at `m*n = 256`, so the comparison isolates the shape: the payoff-tensor cost grows
strongly with `m` (but still polynomially), because the Jacobian assembly cost grows with the number of player blocks, while
the neural-network operator — with architecture `[256, 256, 256]` for every shape in this test — stays
at about constant.

**Caveats.** `c` is hardware-dependent (reference machine: Intel Tiger Lake laptop, 8 logical cores,
Windows, NumPy 2.5/OpenBLAS, SciPy 1.18, Python 3.14); expect ±20–30% on another machine. Use the
values as an order-of-magnitude guide, not as a benchmark.

## Experiments on Minimization Benchmarks

SciPy's `trust-constr` is a widely used general-purpose minimizer, and `fpbvi_solve` applies to minimization over product-of-simplex constraints by using the gradient as the operator. `benchmarks/trust_constr_comparison.py` compares the two methods on the minimization problem defined by `grad_F`. The six smooth test functions — Rosenbrock, an ill-conditioned quadratic, Styblinski–Tang, Rastrigin, Dixon–Price and Zakharov — are evaluated on the flattened point on feasible set $\Delta_n^m$. The two methods are:

| Method         | Solver                                                                                                                                 |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `trust-constr` | `scipy.optimize.minimize` with product-of-simplex constraint given by `Bounds` and `LinearConstraint`, analytic gradient, Hessian-free |
| `fpbvi-auto`   | `fpbvi_solve(grad, x0, jac=False, corrector="auto")`, derivative-free                                                                  |

Both methods use the same gap optimality measure and stopping rule. `fpbvi_solve` stops on this gap directly; `trust-constr` is stopped on the same gap by a callback, with its native criteria disabled.

The table below reports the results in [`benchmark_1e-5.log`](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/benchmarks/benchmark_1e-5.log) and [`benchmark_1e-8.log`](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/benchmarks/benchmark_1e-8.log). Each row aggregates the six test problems and ten starting points, showing solved counts and median wall-clock times for both tolerances.

| dimension  | trust 1e-5 solved | trust 1e-5 median (s) | fpbvi 1e-5 solved | fpbvi 1e-5 median (s) | trust 1e-8 solved | trust 1e-8 median (s) | fpbvi 1e-8 solved | fpbvi 1e-8 median (s) |
| ---------- | ----------------- | --------------------- | ----------------- | --------------------- | ----------------- | --------------------- | ----------------- | --------------------- |
| 1x2        | 60/60             | 0.0147                | 60/60             | 0.0040                | 55/60             | 0.0253                | 60/60             | 0.0069                |
| 1x5        | 60/60             | 0.0239                | 60/60             | 0.0079                | 60/60             | 0.0386                | 60/60             | 0.0114                |
| 1x10       | 60/60             | 0.0346                | 60/60             | 0.0118                | 58/60             | 0.0598                | 60/60             | 0.0195                |
| 1x20       | 60/60             | 0.0412                | 60/60             | 0.0183                | 57/60             | 0.0608                | 60/60             | 0.0248                |
| 1x50       | 59/60             | 0.0722                | 60/60             | 0.0383                | 55/60             | 0.1314                | 60/60             | 0.0594                |
| 1x100      | 60/60             | 0.3378                | 60/60             | 0.1019                | 53/60             | 0.4102                | 60/60             | 0.1517                |
| 1x200      | 49/60             | 1.1000                | 60/60             | 0.9816                | 37/60             | 1.5717                | 60/60             | 1.4499                |
| 2x2        | 60/60             | 0.0217                | 60/60             | 0.0060                | 52/60             | 0.0347                | 60/60             | 0.0082                |
| 2x5        | 60/60             | 0.0496                | 60/60             | 0.0129                | 58/60             | 0.0630                | 60/60             | 0.0170                |
| 2x10       | 60/60             | 0.0754                | 60/60             | 0.0204                | 52/60             | 0.1036                | 60/60             | 0.0249                |
| 2x20       | 60/60             | 0.0953                | 60/60             | 0.0307                | 51/60             | 0.1993                | 60/60             | 0.0420                |
| 2x50       | 60/60             | 0.4376                | 60/60             | 0.0760                | 34/60             | 1.9472                | 60/60             | 0.1280                |
| 2x100      | 60/60             | 1.7206                | 60/60             | 0.9025                | 41/60             | 3.5710                | 60/60             | 1.2605                |
| 5x2        | 60/60             | 0.0325                | 60/60             | 0.0078                | 50/60             | 0.0469                | 60/60             | 0.0117                |
| 5x5        | 60/60             | 0.1075                | 60/60             | 0.0225                | 42/60             | 0.1924                | 60/60             | 0.0275                |
| 5x10       | 60/60             | 0.2162                | 60/60             | 0.0340                | 25/60             | 1.1498                | 60/60             | 0.0503                |
| 5x20       | 60/60             | 0.9816                | 60/60             | 0.1006                | 29/60             | 2.2804                | 60/60             | 0.1403                |
| 10x2       | 60/60             | 0.0597                | 60/60             | 0.0101                | 43/60             | 0.0847                | 60/60             | 0.0163                |
| 10x5       | 60/60             | 0.2359                | 60/60             | 0.0358                | 19/60             | 1.1278                | 60/60             | 0.0505                |
| 10x10      | 55/60             | 1.6764                | 60/60             | 0.0789                | 20/60             | 4.2148                | 60/60             | 0.1232                |
| 10x20      | 50/60             | 2.8256                | 60/60             | 0.6371                | 23/60             | 5.8127                | 60/60             | 0.8719                |
| 20x2       | 60/60             | 0.1041                | 60/60             | 0.0186                | 31/60             | 0.5708                | 60/60             | 0.0290                |
| 20x5       | 59/60             | 1.5305                | 60/60             | 0.0928                | 17/60             | 4.0568                | 60/60             | 0.1748                |
| 20x10      | 40/60             | 5.6025                | 60/60             | 0.6784                | 12/60             | 16.0651               | 60/60             | 0.8947                |
| 50x2       | 50/60             | 0.7551                | 60/60             | 0.0767                | 26/60             | 2.2778                | 60/60             | 0.1130                |
| 100x2      | 50/60             | 2.6502                | 60/60             | 0.5332                | 25/60             | 8.2275                | 60/60             | 1.0703                |
| **all 26** | **1492/1560**     | **0.1298**            | **1560/1560**     | **0.0335**            | **1025/1560**     | **0.3097**            | **1560/1560**     | **0.0529**            |

![Solved rate and median wall-clock time at gap_tol = 1e-8, fpbvi-auto versus trust-constr](https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/benchmark_summary.png)

`fpbvi-auto` solved all 1,560 runs at both tolerances. `trust-constr` solved 1492/1560 (95.6%) at `1e-5` and 1025/1560 (65.7%) at `1e-8`. The overall median wall-clock times are 0.0335 s versus 0.1298 s at `1e-5` (about 3.9× faster for `fpbvi-auto`), and 0.0529 s versus 0.3097 s at `1e-8` (about 5.9× faster).

## Citation

```bibtex
@misc{paper1,
      title={A path-following framework on fiber bundle for variational inequalities},
      author={Hongbo Sun},
      year={2026},
      eprint={2606.00778},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2606.00778}
}

@misc{paper2,
      title={The fixed-point bundle method over product-of-simplex domains arising from game equilibria},
      author={Hongbo Sun},
      year={2026},
      eprint={2609.16158},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2609.16158}
}
```

## License

Released under the [MIT License](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/LICENSE).

---

If you find this repository useful, a ⭐ is much appreciated. Questions and suggestions are welcome
in the [issue tracker](https://github.com/shb20tsinghua/FiberBundle_VI/issues).
