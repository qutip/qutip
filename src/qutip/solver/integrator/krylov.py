import numpy as np
from qutip.core import data as _data
from qutip.core.cy.lindblad_matrix_form import LindbladMatrixForm
from ..integrator import IntegratorException, Integrator
from ..sesolve import SESolver
from ..mesolve import MESolver
from ..mcsolve import MCSolver


__all__ = ["IntegratorKrylov"]


class IntegratorKrylov(Integrator):
    """
    Evolve the state "rho0" finding a reduced form of the time evolution
    operator of a Hamiltonian or Liouvillian "L" by obtaining the projection
    on a set of small dimensional Krylov subspaces. The construction of this
    subspace is performed by the Lanczos, fully-reorthogonalized Lanczos or
    Arnoldi algorithm.

    Usable with ``method="tsit5"`` and :func:`krylovsolve`
    """
    integrator_options = {
        'atol': 1e-7,
        'nsteps': 100,
        'max_step': 1e5,
        'min_step': 1e-5,
        'always_compute_step': False,
        'krylov_dim': 0,
        'sub_system_tol': 1e-7,
        'algorithm': 'auto',
    }
    rhs_format = "solver"

    def __init__(self, system, options: dict):
        self._is_set = False
        self._back = (np.inf, None)
        self._t_cur = 0.0
        self._psi_cur = None
        self._options = self.integrator_options.copy()
        self.options = options

        if self.options["krylov_dim"] <= 0:
            raise ValueError("The option 'krylov_dim', must be an integer "
                             "greater than zero.")

        self._max_step = -np.inf
        self._krylov_dim = self.options["krylov_dim"]

        # Build rhs
        if isinstance(system, _data.Data):
            # Integrator used directly with the constant generator matrix
            trhs, self._matrix_form = system, False
        else:
            rhs = system.rhs() if isinstance(system, MCSolver) else system.rhs
            if not rhs.isconstant:
                raise TypeError(
                    "The integration method krylov only support constant systems."
                )
            self._matrix_form = system.options.get("matrix_form", False)
            trhs = rhs if self._matrix_form else rhs(0).data
 
        if self._matrix_form:
            # Krylov basis elements are not Hermitian, so we cannot assume
            # hermiticity and cannot use the fast path of LMF.
            self.rhs = LindbladMatrixForm(
                trhs.H_nh, trhs.c_ops,
                assume_hermitian_state=False, _H_nh=trhs.H_nh,
            )
            # Without c_ops 1j * L is hermitian
            self._hermitian = trhs.num_collapse == 0 and trhs.H_nh(0).isherm
        else:
            self.rhs = trhs
            self._hermitian = _data.isherm(trhs * 1j)

    def _apply_rhs(self, kvec):
        """
        Apply the generator ``1j * rhs`` to the Krylov element ``kvec``.
        """
        if self._matrix_form:
            return self.rhs.matmul_data(0, kvec, scale=1j)
        return _data.matmul(self.rhs, kvec, scale=1j)

    def _inner(self, left, right):
        """
        Inner product of two Krylov elements: ``<left|right>`` for kets and
        the Hilbert-Schmidt product ``tr(left^dag right)`` for operators.
        """
        if right.shape[1] == 1:
            return _data.inner(left, right)
        return _data.expect(left.adjoint(), right)

    def _algorithm(self, psi):
        if self.options['algorithm'] == 'auto':
            if self._hermitian:
                _algorithm = self._lanczos_full_reorth_algorithm
            else:
                _algorithm = self._arnoldi_algorithm
        elif self.options['algorithm'] == 'arnoldi':
            _algorithm = self._arnoldi_algorithm
        elif self.options['algorithm'] == 'lanczos_fro':
            _algorithm = self._lanczos_full_reorth_algorithm
        elif self.options['algorithm'] == 'lanczos':
            _algorithm = self._lanczos_algorithm
        else:
            raise ValueError("The requested algorithm "
                             f"{self.options['algorithm']} "
                             "for Krylov space construction is not available. "
                             "Possible options are: \'lanczos\', "
                             "\'lanczos_fro\', \'arnoldi\'.")

        if not self._hermitian and _algorithm != self._arnoldi_algorithm:
            # Arnoldi is the only algorithm for open systems in QuTiP atm
            raise ValueError(f"The requested Krylov algorithm "
                             f"{self.options['algorithm']} "
                             "is not supported for non-Hermitian systems.")
        return _algorithm(psi)

    def _lanczos_algorithm(self, psi):
        return self._lanczos_core(psi, max_orthog_steps=2)

    def _lanczos_full_reorth_algorithm(self, psi):
        return self._lanczos_core(psi)

    def _lanczos_core(self, psi, max_orthog_steps=0):
        """
        Computes a basis of the Krylov subspace for the time independent
        Liouvillian 'L', a system state 'psi' and Krylov dimension 'krylov_dim'
        using the Lanczos algorithm with a given orthogonalization function.
        The space is spanned by
        {psi, L psi, L^2 psi, ..., L^(krylov_dim - 1) psi}.

        Parameters
        ------------
        psi: np.ndarray
            State used to calculate Krylov subspace (= first basis state).
        max_orthog_steps: int
            Max. number of previous basis vectors to reorthogonalize against.

        Returns
        ------------
        krylov_trid: np.ndarray
            The tridiagonal matrix of the Krylov subspace.
        krylov_basis: np.ndarray
            The basis vectors of the Krylov subspace.
        """
        krylov_dim = self._krylov_dim
        p0 = self._inner(psi, psi)  # purity
        sp0 = np.sqrt(p0)

        diag = np.zeros(krylov_dim, dtype=complex)
        subdiag = np.zeros(krylov_dim, dtype=complex)
        Q = [psi]

        k = 1
        v = self._apply_rhs(Q[-1])
        diag[0] = self._inner(Q[-1], v) / p0
        v = _data.add(v, Q[-1], -diag[0])
        subdiag[0] = _data.norm.frobenius(v) / sp0
        while k < krylov_dim and subdiag[k-1] > self.options['sub_system_tol']:
            Q.append(_data.mul(v, 1 / subdiag[k-1]))
            v = self._apply_rhs(Q[-1])
            k += 1
            v, ol = self._orthogonalize(Q, v, p0, steps=max_orthog_steps)
            diag[k-1] = ol
            subdiag[k-1] = _data.norm.frobenius(v) / sp0

        krylov_trid = _data.diag["dense"](
            [subdiag[:k-1], diag[:k], subdiag[:k-1]],
            [-1, 0, 1]
        )
        krylov_basis = _data.Dense(
            np.hstack([_data.column_stack(p).to_array() for p in Q])
        )

        return krylov_trid, krylov_basis

    def _orthogonalize(self, Q, v, p0, steps=0):
        """
        Orthogonalizes a new vector `v` against the previous `max_orthog_steps`
        number of Krylov basis vectors in the list `Q`.

        Parameters
        ------------
        Q: list of np.ndarray
            The list of previous Krylov basis vectors.
        v: np.ndarray
            The new vector to orthogonalize.
        p0: float
            The purity of the initial state.
        steps: int, default: 0
            The number of previous basis vectors to reorthogonalize against.
            The default `0` will reorthogonalize w.r.t all.

        Returns
        ------------
        v: np.ndarray
            The orthogonalized vector = new Krylov basis vector.
        ol: float
            The overlap of the orthogonalized vector with the last basis vector
            in `Q`. This is the new off diagonal element of the tridiagonal
            matrix.
        """
        ol = 0
        for q in Q[-steps:]:
            ol = self._inner(q, v) / p0
            v = _data.add(v, q, -ol)
        return v, ol

    def _arnoldi_algorithm(self, psi):
        """
        Computes the Krylov subspace basis for a Hamiltonian 'H', a system
        state 'psi' and Krylov dimension 'krylov_dim' using the Arnoldi
        interation. This results in an upper Hessenberg matrix that in general
        is non-Hermitian. The space is spanned by
        {psi, H psi, H^2 psi, ..., H^(krylov_dim - 1) psi}.

        Parameters
        ------------
        psi: np.ndarray
            State used to calculation Krylov subspace (= first basis state).

        Returns
        ------------
        krylov_hesse: np.ndarray
            The upper triangular matrix of the Krylov subspace.
        krylov_basis: np.ndarray
            The basis vectors of the Krylov subspace.
        """
        krylov_dim = self._krylov_dim
        p0 = self._inner(psi, psi)  # purity
        sp0 = np.sqrt(p0)

        h = np.zeros((krylov_dim + 1, krylov_dim), dtype=complex)
        Q = [psi]

        k = 1
        v = self._apply_rhs(Q[-1])
        h[0, 0] = self._inner(Q[-1], v) / p0
        v = _data.add(v, Q[-1], -h[0, 0])
        h[1, 0] = _data.norm.frobenius(v) / sp0
        while k < krylov_dim and h[k, k-1] > self.options['sub_system_tol']:
            Q.append(_data.mul(v, 1 / h[k, k-1]))
            v = self._apply_rhs(Q[-1])
            k += 1
            for j in range(k):  # removes projections, create upper Hessenberg
                h[j, k-1] = self._inner(Q[j], v) / p0
                v = _data.add(v, Q[j], -h[j, k-1])
            h[k, k-1] = _data.norm.frobenius(v) / sp0

        krylov_hesse = _data.Dense(h[:k, :k])
        krylov_basis = _data.Dense(
            np.hstack([_data.column_stack(p).to_array() for p in Q])
        )
        return krylov_hesse, krylov_basis

    def _compute_krylov_set(self, krylov_tridiag, krylov_basis):
        """
        Compute the eigenenergies, basis transformation operator (U) and e0.
        """
        evals, evecs = _data.eigs(krylov_tridiag, self._hermitian)
        N = evals.shape[0]
        U = _data.matmul(krylov_basis, evecs)

        e0 = _data.one_element_dense((N, 1), (0, 0), 1.0)
        if self._hermitian:
            e0 = evecs.adjoint() @ e0
        else:
            e0 = _data.inv(evecs) @ e0

        return evals, U, e0

    def _compute_psi(self, dt, eigenvalues, U, e0):
        """
        Compute the state at time ``t``.
        """
        phases = _data.Dense(np.exp(-1j * dt * eigenvalues))
        aux = _data.multiply(phases, e0)
        psi = _data.matmul(U, aux)
        if self._matrix_form:
            psi = _data.column_unstack(psi, self._state_shape[0])
        return psi

    def _compute_max_step(self, krylov_tridiag):
        """
        Compute the maximum step length to stay under the desired tolerance.
        """
        n = krylov_tridiag.shape[0]
        facto = np.arange(2, n+1)
        bsprod = np.diag(krylov_tridiag.as_ndarray(), k=-1)

        lnum = np.log(self.options["atol"]) + np.sum(np.log(facto))
        lden = np.sum(np.log(bsprod))
        dt = np.exp(np.real((lnum - lden) / n))

        if dt < self.options["min_step"]:
            raise ValueError(
                f"With the krylov dimension of {self.options['krylov_dim']} "
                f"and desired tolerance of {self.options['atol']}, the "
                f"maximum possible time step size is {dt}. But is smaller "
                f"than the minimum desired time step size of "
                f"{self.options['min_step']}."
            )
        return min(dt, self.options["max_step"])

    def set_state(self, t: float, state0: _data.Data):
        self._t_0 = t
        self._t_cur = t
        self._psi_cur = state0
        self._state_shape = state0.shape

        krylov_tridiag, krylov_basis = self._algorithm(state0)
        self._krylov_state = \
            self._compute_krylov_set(krylov_tridiag, krylov_basis)

        if (
            krylov_tridiag.shape[0] < self._krylov_dim
            or krylov_tridiag.shape[0] == state0.shape[0] * state0.shape[1]
        ):
            # happy_breakdown
            self._max_step = np.inf
            return

        if (
            not np.isfinite(self._max_step)
            or self.options["always_compute_step"]
        ):
            self._max_step = self._compute_max_step(krylov_tridiag)

    def get_state(self, copy=True) -> tuple[float, _data.Data]:
        if self._psi_cur is None:
            return self._t_0, self._compute_psi(0, *self._krylov_state)
        return self._t_cur, self._psi_cur.copy() if copy else self._psi_cur

    def integrate(
        self, t: float, copy: bool = True
    ) -> tuple[float, _data.Data]:
        step = 0
        while t > self._t_0 + self._max_step:
            # The approximation in only valid in the range t_0, t_0 + max step
            # If outside, advance the range
            step += 1
            if step >= self.options["nsteps"]:
                raise IntegratorException(
                    "Maximum number of integration steps "
                    f"({self.options['nsteps']}) exceeded. "
                    "Increase the number of steps or krylov dimension or "
                    "reduce tolerance."
                )
            new_psi = self._compute_psi(self._max_step, *self._krylov_state)
            self.set_state(self._t_0 + self._max_step, new_psi)

        delta_t = t - self._t_0
        psi = self._compute_psi(delta_t, *self._krylov_state)
        self._t_cur = t
        self._psi_cur = psi
        return t, psi.copy() if copy else psi

    def mcstep(
        self, t: float, copy: bool = True
    ) -> tuple[float, _data.Data]:
        if t < self._t_0:
            raise IntegratorException(
                "`t` is outside the integration range: "
                f"{self._t_0}..{self._t_cur}."
            )
        window_end = self._t_0 + self._max_step
        if t > window_end:
            if self._t_cur >= window_end:
                self.set_state(self._t_cur, self._psi_cur)
                window_end = self._t_0 + self._max_step
            if t > window_end:
                t = window_end

        psi = self._compute_psi(t - self._t_0, *self._krylov_state)
        self._t_cur = t
        self._psi_cur = psi
        return t, psi.copy() if copy else psi

    @property
    def options(self) -> dict:
        """
        Supported options by krylov method:

        atol : float, default: 1e-7
            Absolute tolerance.

        nsteps : int, default: 100
            Max. number of internal steps/call.

        min_step, max_step : float, default: (1e-5, 1e5)
            Minimum and maximum time step size before the Krylov basis is
            recalculated.

        krylov_dim: int, default: 0
            Dimension of Krylov approximation subspaces used for the time
            evolution calculation.

        algorithm: str, default: "auto"
            Algorithm for Krylov space constructions. The default ``auto`` will
            choose ``lanczos_fro`` for Hermitian and ``arnoldi`` for
            non-Hermitian systems. Alternatively the standard ``lanczos`` can
            be set for closed systems.

        sub_system_tol: float, default: 1e-7
            Tolerance to detect a happy breakdown. A happy breakdown occurs
            when the initial state is in a subspace of the Hamiltonian smaller
            than ``krylov_dim``.

        always_compute_step: bool, default: False
            If True, the step length is computed each time a new Krylov
            subspace is computed. Otherwise it is computed only once when
            creating the integrator.
        """
        return self._options

    @options.setter
    def options(self, new_options: dict):
        Integrator.options.fset(self, new_options)


SESolver.add_integrator(IntegratorKrylov, 'krylov')
MESolver.add_integrator(IntegratorKrylov, 'krylov')
MCSolver.add_integrator(IntegratorKrylov, 'krylov')
