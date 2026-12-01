import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy import Matrix, shape
from scipy.optimize import root

class jacobi:
    def __init__(self, dim, Lambda, E, coords):
        """
        Initializes a Jacobi structure.

        Parameters
        ----------
        dim : int
            The dimension of the manifold.
        Lambda : sympy.Matrix
            The skew-symmetric bivector matrix.
        E : sympy.Matrix
            The vector field.
        coords : list or tuple
            The coordinate variables.
        """
        self.dim = dim

        if len(coords) != self.dim:
            raise ValueError(
                f"Expected {self.dim} coordinates, "
                f"but received {len(coords)}."
            )
        self.coords = list(coords)

        if shape(Lambda) != (dim, dim):
            raise ValueError(
                "Lambda must be a square matrix of size %d." % dim
            )
        self.Lambda = Lambda

        if shape(E) != (dim, 1):
            raise ValueError(
                "E must be a column vector of size %d." % dim
            )
        self.E = E

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _skew_violation(self):
        """
        Returns the first pair (i, j) with Lambda[i, j] + Lambda[j, i] != 0,
        or None if Lambda is skew-symmetric.
        """
        n = self.dim
        for i in range(n):
            for j in range(n):
                if sp.simplify(self.Lambda[i, j] + self.Lambda[j, i]) != 0:
                    return i, j
        return None

    def _schouten_term(self, i, j, k, simplify=True):
        """
        Component (i, j, k) of

            sum_cyc Lambda^{ia} d_a Lambda^{jk}  +  (E ^ Lambda)^{ijk}.

        This is the coordinate form of the first Jacobi condition, with the
        sign fixed by the bracket {f, g} = Lambda(df, dg) + f E(g) - g E(f):
        it vanishes for all (i, j, k) iff that bracket satisfies the Jacobi
        identity (given the second condition). For E = 0 this is the usual
        Poisson condition [Lambda, Lambda] = 0.
        """
        term = 0
        for a in range(self.dim):
            term += (
                self.Lambda[i, a] * sp.diff(self.Lambda[j, k], self.coords[a])
                + self.Lambda[j, a] *
                sp.diff(self.Lambda[k, i], self.coords[a])
                + self.Lambda[k, a] *
                sp.diff(self.Lambda[i, j], self.coords[a])
            )

        term += (
            self.E[i] * self.Lambda[j, k]
            + self.E[j] * self.Lambda[k, i]
            + self.E[k] * self.Lambda[i, j]
        )

        return sp.simplify(term) if simplify else term

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_jacobi(self, simplify=True, return_reason=False):
        """
        Symbolically checks whether (Lambda, E) defines a Jacobi structure,
        i.e. whether the bracket

            {f, g} = Lambda(df, dg) + f E(g) - g E(f)

        satisfies the Jacobi identity. In coordinates this is equivalent to

            sum_cyc Lambda^{ia} d_a Lambda^{jk} + (E ^ Lambda)^{ijk} = 0
            (first condition, i.e. [Lambda, Lambda] = -2 E ^ Lambda in the
            Schouten convention  [Lambda, Lambda]^{ijk} = 2 sum_cyc ...)

        and

            L_E Lambda = [E, Lambda] = 0   (second condition).

        Parameters
        ----------
        simplify : bool
            Whether to simplify the resulting expressions.
        return_reason : bool
            If True, returns a tuple ``(bool, str)`` where the string
            explains why the check failed (empty if it succeeded).

        Returns
        -------
        bool or (bool, str)
            True if both Jacobi conditions hold identically.
        """
        n = self.dim

        def result(ok, reason=""):
            return (ok, reason) if return_reason else ok

        # Check skew-symmetry
        bad = self._skew_violation()
        if bad is not None:
            i, j = bad
            return result(
                False,
                f"Lambda is not skew-symmetric: "
                f"Lambda[{i}, {j}] + Lambda[{j}, {i}] != 0",
            )

        # First Jacobi condition (see _schouten_term)
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    term = self._schouten_term(i, j, k, simplify)
                    if term != 0:
                        return result(
                            False,
                            f"First Jacobi condition failed at "
                            f"({i}, {j}, {k}): {term} != 0",
                        )

        # Second Jacobi condition:
        # [E, Lambda] = 0
        for i in range(n):
            for j in range(n):
                term = sum(
                    self.E[a] * sp.diff(self.Lambda[i, j], self.coords[a])
                    - self.Lambda[a, j] * sp.diff(self.E[i], self.coords[a])
                    - self.Lambda[i, a] * sp.diff(self.E[j], self.coords[a])
                    for a in range(n)
                )

                if simplify:
                    term = sp.simplify(term)

                if term != 0:
                    return result(
                        False,
                        f"Second Jacobi condition failed at "
                        f"({i}, {j}): {term} != 0",
                    )

        return result(True)

    def sharp_Lambda(self, alpha):
        """
        Computes the sharp map of Lambda applied to a 1-form alpha.

        Parameters
        ----------
        alpha : sympy.Matrix
            A column vector representing a 1-form.

        Returns
        -------
        sympy.Matrix
            The result of applying the sharp map of Lambda to alpha.
        """
        if shape(alpha) != (self.dim, 1):
            raise ValueError(
                "alpha must be a column vector of size %d." % self.dim
            )

        return self.Lambda * alpha

    def sharp_E(self, f):
        """
        Computes the derivative of a function f along the vector field E,
        i.e. E(f).

        Parameters
        ----------
        f : sympy expression
            A scalar function.

        Returns
        -------
        sympy expression
            The function E(f).
        """
        ff = sp.sympify(f)
        result = 0
        for i, coord in enumerate(self.coords):
            result += sp.diff(ff, coord) * self.E[i]
        return sp.simplify(result)

    def bracket(self, f, g):
        """
        Computes the Jacobi bracket of two functions f and g:

            {f, g} = Lambda(df, dg) + f E(g) - g E(f).

        Parameters
        ----------
        f : sympy expression
            A scalar function.
        g : sympy expression
            A scalar function.

        Returns
        -------
        sympy expression
            The Jacobi bracket {f, g}.
        """
        ff = sp.sympify(f)
        gg = sp.sympify(g)
        df = Matrix([sp.diff(ff, coord) for coord in self.coords])
        dg = Matrix([sp.diff(gg, coord) for coord in self.coords])

        return (df.T * self.sharp_Lambda(dg))[0] + ff * self.sharp_E(gg) - gg * self.sharp_E(ff)

    def hamiltonian_vf(self, H):
        """
        Computes the Hamiltonian vector field associated with a function H:

            X_H = Lambda^#(dH) - H E.

        Parameters
        ----------
        H : sympy expression
            A scalar function.

        Returns
        -------
        sympy.Matrix
            The Hamiltonian vector field X_H.
        """
        HH = sp.sympify(H)
        dH = Matrix([sp.diff(HH, coord) for coord in self.coords])
        return self.sharp_Lambda(dH) - HH * self.E

    def is_Casimir(self, C):
        """
        Checks if a function C is a Casimir function for the Jacobi structure,
        i.e. {C, g} = 0 for every function g. With the bracket used in this
        module this is equivalent to

            Lambda^#(dC) = C E   (that is, X_C = 0)   and   E(C) = 0.

        For a Poisson structure (E = 0) it reduces to Lambda^#(dC) = 0.

        Parameters
        ----------
        C : sympy expression
            A scalar function.

        Returns
        -------
        bool
            True if C is a Casimir function, False otherwise.
        """
        CC = sp.sympify(C)
        dC = sp.Matrix([sp.diff(CC, v) for v in self.coords])
        lam = self.sharp_Lambda(dC).applyfunc(sp.simplify)
        return lam.is_zero_matrix is True and sp.simplify(self.sharp_E(C)) == 0

    def poissonization(self, t=None):
        """
        Computes the Poissonization of the Jacobi structure, i.e. the Poisson
        structure on M x R_{>0} given by

            Pi = (1 / t) Lambda + d/dt ^ E.

        Parameters
        ----------
        t : sympy.Symbol, optional
            The extra coordinate. Defaults to ``Symbol('t')``.

        Returns
        -------
        poisson
            The Poissonization, with coordinates ``coords + [t]``.
        """
        n = self.dim
        if t is None:
            t = sp.Symbol('t')
        if t in self.coords:
            raise ValueError(
                f"The symbol {t} is already one of the coordinates; "
                "choose another symbol for the extra variable."
            )

        Lambda_p = Matrix.zeros(n + 1, n + 1)

        for i in range(n):
            for j in range(n):
                Lambda_p[i, j] = self.Lambda[i, j] / t

        for i in range(n):
            Lambda_p[i, n] = -self.E[i]
            Lambda_p[n, i] = self.E[i]

        return poisson(dim=n + 1, Pi=Lambda_p, coords=self.coords + [t])


class poisson(jacobi):
    def __init__(self, dim, Pi, coords):
        """
        Initializes a Poisson structure (a Jacobi structure with E = 0).

        Parameters
        ----------
        dim : int
            The dimension of the manifold.
        Pi : sympy.Matrix
            The skew-symmetric bivector matrix.
        coords : list or tuple
            The coordinate variables.
        """

        if sp.Symbol('p') in coords:
            raise ValueError(
                "The coordinate 'p' is reserved and cannot be used."
            )

        super().__init__(dim, Pi, Matrix.zeros(dim, 1), coords)

    @property
    def Pi(self):
        """
        Returns the Poisson bivector matrix.

        Returns
        -------
        sympy.Matrix
            The Poisson bivector matrix.
        """
        return self.Lambda

    def is_poisson(self, simplify=True, return_reason=False):
        """
        Symbolically checks whether Pi defines a Poisson structure,
        i.e. whether [Pi, Pi] = 0.

        Parameters
        ----------
        simplify : bool
            Whether to simplify the resulting expressions.
        return_reason : bool
            If True, returns a tuple ``(bool, str)`` where the string
            explains why the check failed (empty if it succeeded).

        Returns
        -------
        bool or (bool, str)
            True if the Jacobi condition holds identically.
        """
        # With E = 0 the second Jacobi condition is trivial and the first
        # one is exactly [Pi, Pi] = 0.
        return self.is_jacobi(simplify=simplify, return_reason=return_reason)

    def sharp_Pi(self, alpha):
        """
        Computes the sharp map of Pi applied to a 1-form alpha.

        Parameters
        ----------
        alpha : sympy.Matrix
            A column vector representing a 1-form.

        Returns
        -------
        sympy.Matrix
            The result of applying the sharp map of Pi to alpha.
        """
        return super().sharp_Lambda(alpha)

    def bracket(self, f, g):
        """
        Computes the Poisson bracket of two functions f and g.

        Parameters
        ----------
        f : sympy.Expr
            The first function.
        g : sympy.Expr
            The second function.

        Returns
        -------
        sympy.Expr
            The result of the Poisson bracket {f, g}.
        """
        return super().bracket(f, g)

    def hamiltonian_vf(self, H):
        """
        Computes the Hamiltonian vector field associated with a function H.

        Parameters
        ----------
        H : sympy.Expr
            The Hamiltonian function.

        Returns
        -------
        sympy.Matrix
            The Hamiltonian vector field X_H.
        """
        return super().hamiltonian_vf(H)

    def is_Casimir(self, C):
        """
        Checks if a function C is a Casimir function for the Poisson structure.

        Parameters
        ----------
        C : sympy.Expr
            The function to check.

        Returns
        -------
        bool
            True if C is a Casimir function, False otherwise.
        """
        return super().is_Casimir(C)

    def bi_realization(self, order=4):

        # space coordinates
        x = list(self.coords)
        n = len(x)

        # Cotangent coordinates
        p = sp.symbols(f'p0:{n}')
        eps = sp.Symbol('epsilon')

        if self.is_poisson() != True:
            return "This is not a Poisson structure."

        Pi = self.Lambda

        # Poisson spray:
        # V = - Pi^{ij} p_i d/dx_j
        def V(expr):
            return sum(
                -Pi[i, j] * p[i] * sp.diff(expr, x[j])
                for i in range(n)
                for j in range(n)
            )

        # Compute V^k(x_j)/(k+1)!
        # the flow phi^V* x_j = x^j + tV(x^j) + t^2V^2(x^j)/2! + ... = exp(tV)
        flow_terms = []

        for j in range(n):
            term = x[j]
            terms_j = [term]

            for k in range(1, order + 1):
                term = V(term)
                terms_j.append(term / sp.factorial(k + 1))

            flow_terms.append(terms_j)

        # Recursive construction of alpha
        # alpha_eps = x + eps*a_1 + eps^2*a_2 + eps^3*a_3 + ...
        alpha = sp.Matrix(x)

        for k in range(1, order + 1):

            alpha_subs = {
                x[j]: alpha[j] for j in range(n)
            }

            new_coeffs = []

            # each coeficient is such that
            # phi_eps(alpha_eps(x,p),p) = x
            for j in range(n):

                # phi_epsilon(alpha, p)
                phi_j = alpha[j]

                for r in range(1, k + 1):
                    term = flow_terms[j][r].subs(
                        alpha_subs, simultaneous=True
                    )
                    phi_j += eps**r * term

                # Coefficient a_k of epsilon^k
                residual = sp.series(
                    phi_j, eps, 0, k + 1
                ).removeO().expand().coeff(eps, k)

                new_coeffs.append(-residual)

            # Add the new coefficient
            alpha += eps**k * sp.Matrix(new_coeffs)

        alpha_hat = alpha.applyfunc(
            lambda expr: sp.collect(
                sp.expand(expr), eps
            )
        )

        # beta_epsilon(x,p) = alpha_epsilon(x,-p)
        beta_hat = alpha_hat.subs(
            {p[i]: -p[i] for i in range(n)},
            simultaneous=True
        )

        momentum_coords = list(p)

        return alpha_hat, beta_hat, momentum_coords

    def compute_S_coefficients(self, H, alpha, momentum_coords, order):
        """
        Computes S_1, ..., S_order recursively.

        Parameters
        ----------
        H_hat : sympy expression
            Hamiltonian function.
        alpha : sympy.Matrix
            Approximate realization map alpha(x, p).
        coords : list or tuple
            Coordinates on the manifold.
        momentum_coords : list or tuple
            Cotangent coordinates.
        order : int
            Highest coefficient to compute.

        Returns
        -------
        list
            [S_1, S_2, ..., S_order]
        """

        s = sp.Symbol('s')

        # Step 1: S_0 = 0 and S_1(x) = H(x)
        S = [None, H]

        # Compute the remaining coefficients
        for i in range(1, order):

            # S_s^(i) = sum_{j=1}^i s^j S_j
            S_s = sum(
                s**j * S[j]
                for j in range(1, i + 1)
            )

            # Compute d_x S_s^(i)
            dS = sp.Matrix([
                sp.diff(S_s, x)
                for x in self.coords
            ])

            # Substitute d_x S_s^(i) into alpha(x, p)
            alpha_eval = alpha.subs(
                dict(zip(momentum_coords, dS)),
                simultaneous=True
            )

            # Evaluate H at alpha(d_x S_s^(i))
            H_eval = H.subs(
                dict(zip(self.coords, alpha_eval)),
                simultaneous=True
            )

            # S_(i+1) = 1/(i+1)! * d^i/ds^i at s=0
            S_next = (
                sp.diff(H_eval, s, i)
                .subs(s, 0)
                / sp.factorial(i + 1)
            )

            S.append(sp.simplify(sp.expand(S_next), rational=True))

        return S[1:]

# Utilis

def vf_visualization(vf, coords, grid=20, x_lim=[-5, 5], y_lim=[-5, 5], z_lim=None):

    if len(vf) != len(coords):
        return "The dimension of the vector field and coordnates do not match."

    if len(vf) not in [2, 3]:
        return "This function only works on 2- or 3-dimensions."

    vf_func = sp.lambdify(coords, vf, 'numpy')
    x_vals = np.linspace(x_lim[0], x_lim[1], grid)
    y_vals = np.linspace(y_lim[0], y_lim[1], grid)

    if len(vf) == 2:
        # create mesh
        x_grid, y_grid = np.meshgrid(x_vals, y_vals)

        # evaluate vector field
        vf_values = vf_func(x_grid, y_grid)

        vf_x = np.asarray(vf_values[0], dtype=float).squeeze()
        vf_y = np.asarray(vf_values[1], dtype=float).squeeze()

        # normalize
        norm = np.sqrt(vf_x**2 + vf_y**2)
        norm[norm == 0] = 1

        vf_x_norm = vf_x / norm
        vf_y_norm = vf_y / norm

        # plot

        plt.figure(figsize=(7, 7))
        plt.quiver(x_grid, y_grid, vf_x_norm, vf_y_norm)

        plt.xlabel(coords[0])
        plt.ylabel(coords[1])
        plt.title('Vector Field')
        plt.axis('equal')
        plt.grid()
        plt.show()

    if len(vf) == 3:
        if z_lim is None:
            z_lim = [-5, 5]

        # create z-grid
        z_vals = np.linspace(z_lim[0], z_lim[1], grid)

        x_grid, y_grid, z_grid = np.meshgrid(x_vals, y_vals, z_vals)

        # evaluate the vector field
        vf_x, vf_y, vf_z = vf_func(x_grid, y_grid, z_grid)

        vf_x = np.asarray(vf_x, dtype=float).reshape(x_grid.shape)
        vf_y = np.asarray(vf_y, dtype=float).reshape(y_grid.shape)
        vf_z = np.asarray(vf_z, dtype=float).reshape(z_grid.shape)

        # Create 3D figure
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection='3d')

        # Plot vector field
        ax.quiver(
            x_grid, y_grid, z_grid,
            vf_x, vf_y, vf_z,
            length=0.4,
            normalize=True
        )

        ax.set_xlabel(coords[0])
        ax.set_ylabel(coords[1])
        ax.set_zlabel(coords[2])

        plt.show()



