
import numpy as np
import sympy as sp
from scipy.optimize import root


class PHIntegrator():
    def __init__(self, coords, mom_coords, S, alpha, beta):
        """
        Store the data defining a Poisson Hamiltonian Integrator (PHI).

        The integrator is determined by the truncated generating function
        S^(k) = sum_{j=1}^{k} h^j S_j and by a (homogeneous) symplectic
        bi-realization (alpha, beta). This constructor only stores these
        objects as symbolic expressions; no numerical work is done here
        (see ``integrate``).

        Parameters
        ----------
        coords : sequence of sympy.Symbol, length n
            Coordinates x of the (Poissonized) manifold, e.g. (q, p, z, t)
            for the contact case.
        mom_coords : sequence of sympy.Symbol, length n
            Cotangent (momentum) coordinates xi, one for each entry of
            ``coords``. In ``integrate`` they are replaced by
            P_h = sum_j h^j grad S_j(x).
        S : sequence of sympy expressions
            Coefficients [S_1, S_2, ..., S_k] of the generating function,
            as functions of ``coords``. S_1 is the lifted Hamiltonian
            H_hat = t H. The order of the method is len(S). Entries may be
            anything accepted by ``sympy.sympify`` (e.g. 0 for a vanishing
            S_2).
        alpha : sequence or sympy.Matrix, length n
            Source map alpha(x, xi) of the bi-realization, as a function of
            ``coords`` and ``mom_coords``. It is converted to a column
            ``sympy.Matrix``.
        beta : sequence or sympy.Matrix, length n
            Target map beta(x, xi). For Karasev-type bi-realizations
            beta(x, xi) = alpha(x, -xi). It is converted to a column
            ``sympy.Matrix``.

        Raises
        ------
        ValueError
            If ``mom_coords`` and ``coords`` have different lengths.

        Notes
        -----
        Any other symbol appearing in ``S``, ``alpha`` or ``beta`` (for
        example ``epsilon`` in approximate bi-realizations, or physical
        parameters) must be given a numerical value before the integration
        runs. ``integrate`` substitutes ``epsilon`` and raises an error if
        other free symbols remain.
        """

        n = len(coords)
        if len(mom_coords) != n:
            raise ValueError(
                f"Expecting {n} moment coordinates, received {len(mom_coords)}."
            )
        self.coords = coords
        self.mom_coords = mom_coords

        # Simplify S and transform alpha and beta in sp.matrix
        S = [sp.sympify(e) for e in S]
        alpha = sp.Matrix(alpha)
        beta = sp.Matrix(beta)

        self.S = S
        self.alpha = alpha
        self.beta = beta

    def integrate(self, x0, tspan, h, epsilon_value = 0.1, use_jacobian=True, tol: float = 1e-12):
        """
        Integrate the Hamiltonian system with the Poisson Hamiltonian Integrator (PHI).

        Each step uses the truncated generating function S^(k) = sum_j h^j S_j
        and the (exact or approximate) bi-realization (alpha, beta):

            1. solve  alpha(y_n, sum_j h^j grad S_j(y_n)) = x_n   for y_n  (implicit)
            2. update x_{n+1} = beta(y_n, sum_j h^j grad S_j(y_n))

        The order of the method is the number of coefficients S_j stored in
        ``self.S``. The implicit equation is solved numerically with
        ``scipy.optimize.root``, using x_n as the initial guess.

        Parameters
        ----------
        x0 : array_like, shape (n,)
            Initial condition, with n = len(self.coords).
        tspan : tuple (t0, tf)
            Integration interval in physical time.
        h : float
            Step size in the rescaled time s = t / epsilon_value. The physical
            step is therefore h * epsilon_value.
        epsilon_value : float, default 0.1
            Numerical value substituted for the symbol ``epsilon`` in ``S``,
            ``alpha`` and ``beta``. It is also the time-rescaling factor
            (see ``h``). Symbols with other names are left untouched.
        Integrate the Hamiltonian system with the Jacobi Hamiltonian Integrator (JHI).
    
        Each step uses the truncated generating function S^(k) = sum_j h^j S_j
        and the (exact or approximate) bi-realization (alpha, beta):
    
            1. solve  alpha(y_n, sum_j h^j grad S_j(y_n)) = x_n   for y_n  (implicit)
            2. update x_{n+1} = beta(y_n, sum_j h^j grad S_j(y_n))
    
        The order of the method is the number of coefficients S_j stored in
        ``self.S``. The implicit equation is solved numerically with
        ``scipy.optimize.root``, using x_n as the initial guess.
    
        Parameters
        ----------
        x0 : array_like, shape (n,)
            Initial condition, with n = len(self.coords).
        tspan : tuple (t0, tf)
            Integration interval in physical time.
        h : float
            Step size in the rescaled time s = t / epsilon_value. The physical
            step is therefore h * epsilon_value.
        epsilon_value : float, default 0.1
            Numerical value substituted for the symbol ``epsilon`` in ``S``,
            ``alpha`` and ``beta``. It is also the time-rescaling factor
            (see ``h``). Symbols with other names are left untouched.
        use_jacobian : bool, default True
            If True, the analytic Jacobian of alpha with respect to y is
            generated symbolically and passed to the nonlinear solver.
            Otherwise the solver approximates it by finite differences.
        tol : float, default 1e-12
            Tolerance passed to ``scipy.optimize.root``.
    
        Returns
        -------
        times : ndarray, shape (n_steps + 1,)
            Time grid in physical time, from t0 to tf.
        trajectory : ndarray, shape (n_steps + 1, n)
            Numerical solution; ``trajectory[k]`` is the state at ``times[k]``.
    
        Raises
        ------
        ValueError
            If len(x0) != n, or if after substituting the momenta there remain
            free symbols (parameters without a numerical value) in the equations.
        RuntimeError
            If the implicit equation cannot be solved at some step (the solver
            fails and the residual is above 1e-10 * (1 + max|x_n|)).
    
        Notes
        -----
        The symbolic expressions are lambdified once, outside the time loop
        (with common-subexpression elimination), so the cost per step is that of
        the numerical solve.
    
        Known issue: if (tf - t0)/epsilon_value is not a multiple of h, an extra
        step is added and ``times[-1]`` is set to tf, but that step still uses the
        full size h instead of the remainder ``rem``. The last point therefore
        corresponds to time t0 + n_steps*h*epsilon, not to tf. To fix it, pass
        ``rem`` to the last step.
        """
        n = len(self.coords)
        if len(x0) != n:
            raise ValueError(
                f"Initial value {x0} must be dimension {n}."
            )

        # substitute the epsilon_value in S, alpha and beta
        values = {"epsilon": epsilon_value}

        subs = {}
        for expr in [*self.S, *self.alpha, *self.beta]:
            for s in expr.free_symbols:
                if s.name in values:
                    subs[s] = sp.sympify(values[s.name])

        S = [e.xreplace(subs) for e in self.S]
        alpha = self.alpha.xreplace(subs)
        beta = self.beta.xreplace(subs)

        # compute P_h = sum_j h^j grad(S_j)
        h_D = sp.Dummy("h")
        P = sp.zeros(n, 1)
        for j, S_j in enumerate(S, start=1):
            grad = sp.Matrix([sp.diff(S_j, c) for c in self.coords])
            P += h_D**j * grad

        # momentum -> P_h (substitution of mom_coords + P in alpha/beta )
        mom_subs = dict(zip(self.mom_coords, P))
        alpha_P = alpha.xreplace(mom_subs)
        beta_P = beta.xreplace(mom_subs)

        # x_n is a numerical argument
        xn = [sp.Dummy(f"xn{i}") for i in range(n)]
        residual = alpha_P - sp.Matrix(xn)

        # verify if all variables were substituted
        coords_set = set(self.coords)
        bad = (residual.free_symbols - coords_set - set(xn) - {h_D}) | (
            beta_P.free_symbols - coords_set - {h_D}
        )
        if bad:
            raise ValueError(
                f"There are unsubstituted symbols: {bad}. "
                f"Substitute its values first."
            )

        # lambdify once (with CSE to share subexpressions)
        res_f = sp.lambdify([self.coords, xn, h_D], residual,
                            modules="numpy", cse=True)
        beta_f = sp.lambdify([self.coords, h_D], beta_P,
                             modules="numpy", cse=True)

        def residual_num(y, x_n, h_val):
            return np.asarray(res_f(y, x_n, h_val), dtype=float).reshape(n)

        def beta_num(y, h_val):
            return np.asarray(beta_f(y, h_val), dtype=float).reshape(n)

        # compute jacobian if True
        jac_f = None
        if use_jacobian:
            jac_f = sp.lambdify(
                [self.coords, h_D], alpha_P.jacobian(self.coords),
                modules="numpy", cse=True,
            )

            def jac_num(y, h_val):
                return np.asarray(jac_f(y, h_val), dtype=float).reshape(n, n)

        # Defined the numerical step
        def step(x_n, h):
            x_n = np.asarray(x_n, dtype=float)

            jac = None if jac_f is None else (lambda y: jac_num(y, h))
            sol = root(lambda y: residual_num(y, x_n, h), x_n, jac=jac, tol=tol)

            res_ok = np.max(np.abs(sol.fun)) <= 1e-10 * (1.0 + np.max(np.abs(x_n)))
            if not (sol.success or res_ok):
                raise RuntimeError(
                    f"The implicit equation could not be solved: {sol.message} "
                    f"(|residual|_inf = {np.max(np.abs(sol.fun)):.2e})"
                )
            
            y_n = sol.x

            return beta_num(y_n, h)


        """
        Prepering the numerical steps
        """

        t0, tf = tspan
        t0, tf = t0/epsilon_value, tf/epsilon_value

        T = tf-t0
        n_full = int(np.floor(T / h + 1e-9))
        rem = T - n_full * h
        if rem < 1e-9 * h:
            rem = 0.0
        n_steps = n_full + (1 if rem > 0 else 0)

        times = t0 + h * np.arange(n_steps + 1)
        times[-1] = tf if n_steps > 0 else t0
        
        x_n = np.asarray(x0, dtype=float)
        trajectory = np.empty((n_steps + 1, n))
        trajectory[0] = x_n
        
        for k in range(n_steps):
            x_next = step(x_n, h)
            x_n = x_next
            trajectory[k + 1] = x_n
        
        return times*epsilon_value, trajectory
