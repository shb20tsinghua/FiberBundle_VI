"""Path-following solver for variational inequalities over product-of-simplex.

``fpbvi_solve`` solves ``VI(F, Delta_{n_1} x ... x Delta_{n_m})`` by a
single-level predictor-corrector path-following iteration. The operator
interface is either ``value_Jaco(x) -> (F, JF)`` (``jac=True``), a value
function plus a separate Jacobian (``jac=Jaco``), or a value function alone
(``jac=None`` or ``jac=False``, derivative-free mode with an internal Broyden
approximation).
"""
from .fpbvi_solver import fpbvi_solve

__version__ = "1.1.0"

__all__ = ["fpbvi_solve", "__version__"]
