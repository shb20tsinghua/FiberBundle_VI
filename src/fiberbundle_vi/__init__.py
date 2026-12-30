"""Path-following solver for variational inequalities over product-of-simplex.

``fpbvi_solve`` solves ``VI(F, Delta_{n_1} x ... x Delta_{n_m})`` by a
predictor-corrector path-following iteration.
"""
from .fpbvi_solver import fpbvi_solve

__version__ = "1.3.0"

__all__ = ["fpbvi_solve", "__version__"]
