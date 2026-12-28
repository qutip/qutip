import functools
import itertools
import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
import scipy.integrate as integrate

from .. import Qobj, QobjEvo
from ..core import data as _data
from ..core.environment import BosonicEnvironment
from ..typing import EopsLike, QobjEvoLike
from .mesolve import MESolver
from .result import Result
from .solver_base import Solver
from .cy._ulme import split_dense, merge_dense


__all__ = ["ulmesolve", "ULMESolver", "UL_transform"]


_ULME_DEFAULT_OPTIONS = {
    "ULME_creation": "convolution",
    "use_lamb_shift": True,
    "eigen_pv_integral_limits": 50,
    "convolution_ODE_method": "tsit5",
    "convolution_ODE_options": {},
    "JC_options": {"atol": None, "rtol": 1e-3},
    "conv_tol": 0,
}


def ulmesolve(
    H: QobjEvoLike,
    rho0: Qobj,
    tlist: ArrayLike,
    a_ops: (
        list[tuple[QobjEvoLike, BosonicEnvironment]]
        | tuple[QobjEvoLike, BosonicEnvironment]
    ),
    *,
    c_ops: list[QobjEvoLike] = None,
    e_ops: EopsLike | list[EopsLike] | dict[Any, EopsLike] = None,
    args: dict[str, Any] = None,
    options: dict[str, Any] = None,
) -> Result:
    """
    Evolution of a density matrix using the Universal Lindblad Master Equation
    (ULME). This solver is suitable for open systems where the secular
    approximation is not fully justified.

    Parameters
    ----------
    H : :obj:`.Qobj`, :obj:`.QobjEvo` or :obj:`.QobjEvo` compatible format.
        System Hamiltonian. Can be time-independent or time-dependent.
        H cannot be a pre-made Liouvillian superoperator.

    rho0 : :obj:`.Qobj`
        Initial state density matrix or state vector (ket).

    tlist : array_like
        List of times for which to save the state.

    a_ops : [list of] tuple[:obj:`.Qobj` | :obj:`.QobjEvo`, BosonicEnvironment]
        Single or list of system-bath coupling operators and their
        corresponding environments. All baths must be independent.
        Bosonic coupling operator need to be Hermitian.

    e_ops : list of :obj:`.Qobj` / callback function, optional
        Single operator or list of operators for which to evaluate
        expectation values.

    c_ops : list of :obj:`.QobjEvo` compatible format, optional
        List of collapse operators.

    args : dict, optional
        Dictionary of parameters for time-dependent Hamiltonians or coupling
        operators.

    options : dict, optional
        Options for the solver. All options for mesolve are supported.
        ULME-specific are:

        - | use_lamb_shift : bool, default: True
          | Whether to calculate and include the Lamb shift correction in the
            effective Hamiltonian.
        - | ULME_creation : str, default: "convolution"
          | Method used to construct the Lindblad jump operators.
          | "eigen": eigen-decomposition of the Hamiltonian, constant system
            only.
          | "convolution": Integration in the interaction picture, general.
        - | eigen_pv_integral_limits : float, default: 50
            Limit of the power_spectrum integral for the Lamb shift operator
            with the eigen method.
        - | convolution_ODE_method: str, default: "tsit5"
          | ODE method used for the convolution ULME_creation method.
        - | convolution_ODE_options: dict, default: {},
          | Options for the ODE integrator used for the convolution method.
        - | JC_options: dict, default: {"atol": None, "rtol": 1e-3},
          | Options used to build the jump correlator for the convolution
            method.
        - | conv_tol: float, default: 0
          | Convergence tolerance of the operator for the convolution method.
            Speed up computation but lower precision and can terminates early
            with time-dependent systems.

        All options are listed in ``ULMESolver.options``'s docstring.

    Returns
    -------
    result : :obj:`.Result`
        An instance of the class :obj:`.Result`, containing expectation
        values and/or states.
    """
    c_ops = c_ops if c_ops is not None else []
    if not isinstance(c_ops, (list, tuple)):
        c_ops = [c_ops]
    c_ops = [QobjEvo(c_op, args=args, tlist=tlist) for c_op in c_ops]

    H = QobjEvo(H, args=args, tlist=tlist)
    a_ops = _parse_a_ops(a_ops, args, tlist)
    solver = ULMESolver(H, a_ops, c_ops=c_ops, options=options)
    return solver.run(rho0, tlist, e_ops=e_ops)


class ULMESolver(MESolver):
    """
    Universal Lindblad Master Equation evolution of a density matrix for a
    given Hamiltonian and set of baths and their corresponding coupling
    operators.

    The ULME provides a completely positive and trace-preserving (CPTP)
    description of open system dynamics that remains valid beyond the
    standard secular approximation.

    See: https://journals.aps.org/prb/abstract/10.1103/PhysRevB.102.115109

    Parameters
    ----------
    H : :obj:`.Qobj`, :obj:`.QobjEvo`
        Possibly time-dependent Hamiltonian as a Qobj or QobjEvo.
        List of [:obj:`.Qobj`, :obj:`.Coefficient`] or callable that
        can be made into :obj:`.QobjEvo` are also accepted.
        Note that H cannot be a superoperator.

    a_ops : list of tuple[:obj:`.Qobj` | :obj:`.QobjEvo`, BosonicEnvironment]
        List of tuples where each contains a system-bath coupling
        operator and its corresponding :obj:`BosonicEnvironment`. All baths are
        assumed to be independent.
        Bosonic coupling operator need to be Hermitian.

    c_ops : list of :obj:`.Qobj`, :obj:`.QobjEvo`
        Single collapse operator, or list of collapse operators, or a list
        of Lindblad dissipator. None is equivalent to an empty list.

    options : dict, optional
        Options for the solver,
        ULME-specific settings are:

        - "ULME_creation": Method for creating jump operators.
        - "use_lamb_shift": Whether to include the Lamb shift.
        - ...

        See :obj:`ULMESolver.options` and
        `Integrator <./classes.html#classes-ode>`_ for a list of all options.

    Attributes
    ----------
    stats: dict
        Diverse diagnostic statistics of the evolution.
    """
    name = "Universal Lindblad equation"
    solver_options = {**MESolver.solver_options, **_ULME_DEFAULT_OPTIONS}
    def __init__(
        self,
        H: Qobj | QobjEvo,
        a_ops: list[tuple[Qobj | QobjEvo, BosonicEnvironment]],
        c_ops: Qobj | QobjEvo | list[Qobj | QobjEvo] = None,
        *,
        options: dict = None
    ):
        self.H = QobjEvo(H, copy=False)
        if self.H.issuper:
            raise TypeError("ULME cannot be used with superoperator H")
        self.a_ops = _parse_a_ops(a_ops, strict=True)

        c_ops = c_ops or []
        c_ops = [c_ops] if isinstance(c_ops, (Qobj, QobjEvo)) else c_ops
        for c_op in c_ops:
            if not isinstance(c_op, (Qobj, QobjEvo)):
                raise TypeError("All `c_ops` must be a Qobj or QobjEvo")

        for i, (op, _) in enumerate(self.a_ops):
            if op.dims != self.H.dims:
                raise ValueError(
                    f"Dimension mismatch in a_ops[{i}]: "
                    f"Hamiltonian dims {self.H.dims} "
                    f"do not match coupling operator dims {op.dims}."
                )

        self._num_collapse = len(self.a_ops)
        self.options = options

        use_lamb_shift = self.options["use_lamb_shift"]

        self.L_ops, self.lamb_shifts = _make_operators(
            self.H, self.a_ops, use_lamb_shift, self.options
        )

        super().__init__(
            self.H + sum(self.lamb_shifts),
            self.L_ops + c_ops,
            options=self.options,
        )

    @property
    def options(self) -> dict:
        """
        Solver's options:

        store_final_state: bool, default: False
            Whether or not to store the final state of the evolution in the
            :obj:`.Result` object.

        store_states: bool, default: None
            Whether or not to store the state vectors or density matrices.
            If `None` the states will be saved if no expectation operators are
            given.

        normalize_output: bool, default: True
            Normalize output state to hide ODE numerical errors.

        progress_bar: str {"text", "enhanced", "tqdm", ""}, default: ""
            The type of progress bar to use. 'tqdm' requires the installation
            of the ``tqdm`` module. An empty string or ``False``
            disables the progress bar.

        progress_kwargs: dict, default: {"chunk_size": 10}
            Arguments to pass to the progress_bar. Qutip's bars use
            ``chunk_size``.

        method: str, default: "adams"
            Which ODE integration method to use. All available ODE method can
            be listed with the ``avail_integrators`` method.

        ULME_creation: str {"eigen", "convolution"}, default: "convolution"
            Method used to construct the Lindblad jump operators:

            - "eigen": Constructs dissipators via the eigen-decomposition
              of the Hamiltonian. This requires a time-independent system
              (Hamiltonian and coupling operators) and utilizes the bath's
              ``power_spectrum``.

            - "convolution": Constructs dissipators by convolving the coupling
              operator with the bath's ``jump_correlator`` in the interaction
              picture. Works for time-dependent systems and is
              generally faster than "eigen" when the Lamb shift is included.

        use_lamb_shift: bool, default: True
            Whether to calculate and include the Lamb shift correction in the
            effective Hamiltonian.

        eigen_pv_integral_limits : float, default: 50
            Limit of the power_spectrum integral for the Lamb shift operator
            with the eigen method.

        convolution_ODE_method: str, default: "tsit5"
            The convolution ULME_creation method require solving a set of
            coupled differential equations for each dissipators until
            convergence. ODE method used for that step.
            For time dependent system this integration happen at each
            step of the ulmesolve evolution. Some scipy ODE methods, such as
            "adams" or "bdf" can only have one instance at a time, so using
            them both for the ulmesolve evolution and the convolution evolution
            should be avoided.

        convolution_ODE_options: dict, default: {}
            Options for the ODE integrator used for the convolution ODE.

        JC_options: dict, default: {"atol": None, "rtol": 1e-3}
            Options used to build the jump correlator used in the convolution
            ODE.

        conv_tol: float, default: 0
            Convergence tolerance of the operators for the convolution method.
            Speed up computation but lower precision and can terminates early
            with time-dependent systems.
        """
        return self._options

    @options.setter
    def options(self, new_options):
        Solver.options.fset(self, new_options)

    def _argument(self, args):
        """Update the args, for the `rhs` and other operators."""
        if args:
            raise NotImplementedError(
                "ulmesolve does not support updating arguments"
            )


def UL_transform(
    H: Qobj | QobjEvo,
    a_ops:
        tuple[Qobj | QobjEvo, BosonicEnvironment]
        | list[tuple[Qobj | QobjEvo, BosonicEnvironment]],
    options: dict=None
) -> tuple[Qobj | QobjEvo, list[Qobj | QobjEvo]]:
    """
    Transform the system according to universal lindblad equation.
    It shifts the Hamiltonian energies according to the Lamb shift and
    computes the dissipators.

    Parameters
    ----------
    H: Qobj or QobjEvo
        Possibly time-dependent Hamiltonian as a Qobj or QobjEvo.
        Note that H cannot be a superoperator.

    a_ops: list of tuple of (Qobj | QobjEvo, BosonicEnvironment)
        One or multiple coupling operators with their bath as
        BosonicEnvironment. The bath must be independent.

        .. note::

            The power_spectrum and jump_correlator of the baths are used.
            When possible, computing analytically the jump_correlator will
            provide less numerical error.

        .. note::

            Coupling operators must be Hermitian.

    options: dict, optional
        Options used to compute the operators. The following options are used:

        - | use_lamb_shift : bool, default: True
          | Whether to calculate and include the Lamb shift correction in the
            effective Hamiltonian.
        - | ULME_creation : str, default: "convolution"
          | Method used to construct the Lindblad jump operators.
          | "eigen": eigen-decomposition of the Hamiltonian, constant system
            only.
          | "convolution": Integration in the interaction picture, general.
        - | eigen_pv_integral_limits : float, default: 50
            Limit of the power_spectrum integral for the Lamb shift operator
            with the eigen method.
        - | convolution_ODE_method: str, default: "tsit5"
          | ODE method used for the convolution ULME_creation method.
        - | convolution_ODE_options: dict, default: {},
          | Options for the ODE integrator used for the convolution method.
        - | JC_options: dict, default: {"atol": None, "rtol": 1e-3},
          | Options used to build the jump correlator for the convolution
            method.
        - | conv_tol: float, default: 0
          | Convergence tolerance of the operator for the convolution method.
            Speed up computation but lower precision and can terminates early
            with time-dependent systems.

    Returns
    -------
    H, c_ops:
        The corrected Hamiltonian and collapse operators.
        These are formated so they can be used directly in mesolve or mcsolve.
    """
    options = {
        **_ULME_DEFAULT_OPTIONS,
        **(options or {}),
    }
    if not isinstance(H, (Qobj, QobjEvo)):
        raise TypeError("H must be a Qobj or QobjEvo")
    H_evo = QobjEvo(H, copy=False)

    use_lamb_shift = options["use_lamb_shift"]
    a_ops = _parse_a_ops(a_ops, strict=True)
    c_ops, lamb_shifts = _make_operators(H_evo, a_ops, use_lamb_shift, options)

    return H_evo + sum(lamb_shifts), c_ops


def _parse_a_ops(a_ops, args=None, tlist=None, strict=False):
    """
    Normalize ``a_ops`` to a list of ``(QobjEvo, BosonicEnvironment)``.
    Accepts a single pair, a list of pairs or a tuple of pairs.
    """
    if not a_ops:
        raise ValueError(
            "At least one (operator, environment) pair is required in a_ops."
        )
    if (
        isinstance(a_ops, (tuple, list))
        and len(a_ops) == 2
        and isinstance(a_ops[1], BosonicEnvironment)
    ):
        a_ops = [a_ops]
    elif isinstance(a_ops, tuple):
        a_ops = list(a_ops)
    if not isinstance(a_ops, list):
        raise TypeError(
            "a_ops must be a list of (operator, environment) tuples."
        )

    parsed = []
    for i, pair in enumerate(a_ops):
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise TypeError(
                f"a_ops[{i}] must be an (operator, environment) pair."
            )
        op, env = pair
        if not isinstance(env, BosonicEnvironment):
            raise TypeError(
                f"The environment for a_ops[{i}] must be a "
                f"BosonicEnvironment instance, but got {type(env)}."
            )
        if strict and not isinstance(op, (Qobj, QobjEvo)):
            raise TypeError(
                f"The operator for a_ops[{i}] must be a "
                f"Qobj or QobjEvo instance, but got {type(op)}."
            )
        if strict and isinstance(op, Qobj) and not op.isherm:
            raise TypeError(
                f"The operator for a_ops[{i}] must be a Hermitian"
            )

        parsed.append((QobjEvo(op, args=args, tlist=tlist, copy=False), env))
    return parsed


def _make_operators(
    H: QobjEvo,
    a_ops: list[tuple[QobjEvo, BosonicEnvironment]],
    use_lamb_shift: bool,
    options: dict,
):
    """
    Build the jump operator and Lamb shift for one system-bath coupling.

    Returns
    -------
    L : QobjEvo
        Jump operator. A Qobj when the system is constant.
    lamb_shift : QobjEvo or {0}
        Lamb shift Hamiltonian, 0 when ``use_lamb_shift`` is False.
    """
    # TODO: Add, coupled and Fermionic environment support?
    options = options or {}
    method = options.get("ULME_creation", "convolution")

    c_ops = []
    lamb_shifts = []

    if method == "eigen":
        if not H.isconstant:
            raise TypeError(
                "ULME_creation='eigen' requires a time-independent Hamiltonian"
            )
        vals, vecs = H(0).eigenstates(output_type="oper")
        for op, env in a_ops:
            L, LL = _operators_eigen(
                vals, vecs, op, env, use_lamb_shift, options
            )
            c_ops.append(L)
            lamb_shifts.append(LL)
    elif method == "convolution":
        for op, env in a_ops:
            L, LL =  _operators_prop(H, op, env, use_lamb_shift, options)
            c_ops.append(L)
            lamb_shifts.append(LL)
    else:
        raise ValueError(
            f"Unknown ULME_creation method {method!r}, "
            "expected 'eigen' or 'convolution'."
        )
    return c_ops, lamb_shifts


# ---------------------------------------------------------------------------
# "eigen" method: constant system, eigen-decomposition of H.
# ---------------------------------------------------------------------------

def _operators_eigen(
    vals: ArrayLike,
    vecs: Qobj,
    X: QobjEvo,
    env: BosonicEnvironment,
    use_lamb_shift: bool,
    options: dict,
):
    if not X.isconstant:
        # TODO: Not needed for the dissipator.
        # The dissipator could be computed at each time-step
        raise TypeError(
            "ULME_creation='eigen' requires a time-independent "
            "coupling operator."
        )

    X_diag = (vecs.dag() @ X(0) @ vecs)
    X_np = X_diag.full()
    X_data = X_diag.data

    def _g_w(w):
        return env.power_spectrum(w)**0.5 / (2 * np.pi)

    L_res = _data.Dense(_g_w(-np.subtract.outer(vals, vals)))
    L_H = _data.multiply(X_data, L_res) * (np.pi * 2)
    if not use_lamb_shift:
        return QobjEvo(vecs @ Qobj(L_H) @ vecs.dag()), 0

    # TODO: Find from the power_spectrum using a tolerance?
    # Finding the range at which it's drop a factor of X.
    # With spectrum scaling at 1/w, this can get huge rapidly...
    limit = options.get("eigen_pv_integral_limits", 50)

    @functools.lru_cache(maxsize=None)
    def _integral(e1, e2):
        # Shift the spectrum by the energies to let a leeway of limit each side
        wMin = min(-e1, -e2) - limit
        wMax = max(-e1, -e2) + limit
        return integrate.quad(
            lambda w: _g_w(w + e1) * _g_w(w + e2),
            wMin, wMax, weight='cauchy', wvar=0
        )[0] * (-2 * np.pi)

    N = len(vals)
    fs = np.zeros((N, N, N), dtype=float)
    # The error from rounding should be less than integrate.quad's.
    # Help with caching
    if limit < 1e15:  # Avoid limit = np.inf
        precision = int(np.round(15 - np.log10(limit), 0))
    else:
        precision = 10
    # TODO: optimization
    # When X is sparse, loop only on the non-zeros values
    for i, j, k in itertools.product(range(N), repeat=3):
        e1 = np.round(vals[i] - vals[j], precision)
        e2 = np.round(vals[k] - vals[j], precision)
        if e1 < e2:
            # _integral(a, b) = _integral(b, a)
            # Swap to use cache to compute only one pair
            e1, e2 = e2, e1
        fs[i, j, k] = _integral(e1, e2)

    LL = np.einsum("ijk,ij,jk->ik", fs, X_np, X_np)
    LL = (LL + LL.T.conj()) / 2
    return (
        QobjEvo(vecs @ Qobj(L_H) @ vecs.dag()),
        QobjEvo(vecs @ Qobj(LL) @ vecs.dag()),
    )

# ---------------------------------------------------------------------------
# "convolution" method: integration in the interaction picture.
# ---------------------------------------------------------------------------

def _operators_prop(H, X, env, use_lamb_shift, options):
    op = ULOP(H, X, env, use_lamb_shift, options)
    if H.isconstant and X.isconstant:
        return (
            QobjEvo(op.L(0)),
            (QobjEvo(op.lamb_shift(0)) if use_lamb_shift else 0),
        )
    return QobjEvo(op.L), (QobjEvo(op.lamb_shift) if use_lamb_shift else 0)


class ULOP():
    """
    Jump operator and Lamb shift of the ULME at time ``t``, computed by
    integrating, over the relative time ``s``, the coupling operator in the
    interaction picture (with reference time ``t``) against the bath's
    ``jump_correlator`` ``g``:

    .. math::

        L(t) = \\int_{-\\infty}^\\infty ds g(s) X_I(t - s)

    The Lamb shift needs nested (second order) integrals of the same
    quantities.

    All integrals are computed together in one ODE in ``s``. The integrated
    variables are stacked as columns of a single dense matrix, ordered as
    ``[Up, Um, Lp, Lm, Yp, Ym]`` (the last two only with the Lamb shift):

    - ``Up``, ``Um``: propagators forward (``t -> t + s``) and backward.
    - ``Lp``, ``Lm``: integrals of ``g*(s) X_I(t + s)`` and ``g(s) X_I(t - s)``.
    - ``Yp``, ``Ym``: second order integrals for the Lamb shift.

    Parameters
    ----------
    H, X : QobjEvo
        System Hamiltonian and Hermitian coupling operator.
    env : BosonicEnvironment
        Bath defining the jump_correlator
    options : dict, optional
        ``JC_options`` controls the integration window for ``g``.
    """
    # TODO
    # Add interpolation step and periodic support:
    # Knowing the period T, keep previous operators and when t>T use
    # interpolation.
    def __init__(self, H, X, env, use_lamb_shift, options=None):
        options = options or {}
        self.H = H
        self.X = X
        self.dtype = None
        self.size = H.shape[0]
        self._with_lamb = use_lamb_shift
        self._ncols = 6 if self._with_lamb else 4
        self._conv_tol = options.get("conv_tol", 1e-4)

        self.t = None
        self._L = None
        self._lamb = None

        integrator = Solver.avail_integrators()[
            options.get("convolution_ODE_method", "tsit5")
        ]
        integrator_options = options.get("convolution_ODE_options", {})
        self._integrator = integrator(self._rhs, integrator_options)

        jc_options = {
            **_ULME_DEFAULT_OPTIONS["JC_options"],
            **options.get("JC_options", {}),
        }
        self.g = env.jump_correlator_function(**jc_options)
        self._t_max = getattr(self.g, "tMax", None)
        if self._t_max is None:
            warnings.warn(
                "env's jump_correlator_function did not report a tMax; "
                "using 1000 as a fallback.",
                RuntimeWarning,
            )
            self._t_max = 1000.
            self._t_scale = 1.
        else:
            self._t_scale = self._t_max / 100

    def _initial_state(self):
        eye = _data.dense.identity(self.size)
        zero = _data.dense.zeros(self.size, self.size, fortran=True)
        self._tmp = zero.copy()

        if self._with_lamb:
            initial = merge_dense([eye, eye, zero, zero, zero, zero])
        else:
            initial = merge_dense([eye, eye, zero, zero])
        return initial

    def _rhs(self, s, state):
        Up, Um, Lp, Lm, *_ = split_dense(state, self.size)
        # OPTIMIZE: Reuse _derr buffer.
        _derr = _data.dense.zeros(self.size**2, self._ncols, fortran=True)
        dUp, dUm, dLp, dLm, *dY = split_dense(_derr, self.size)

        g = self.g(s)

        # Inplace needed for this to work
        # Propagator adjoint
        self.H.adjoint_rmatmul_data(self.t + s, Up, out=dUp, scale=1j)
        self.H.adjoint_rmatmul_data(self.t - s, Um, out=dUm, scale=-1j)

        # diffusion correction terms
        self._tmp = _data.imul_dense(self._tmp, 0)
        self._tmp = self.X.adjoint_rmatmul_data(self.t + s, Up, out=self._tmp)
        _data.matmul_dag_dense(self._tmp, Up, out=dLp, scale=g.conjugate())
        self._tmp = _data.imul_dense(self._tmp, 0)
        self._tmp = self.X.adjoint_rmatmul_data(self.t - s, Um, out=self._tmp)
        _data.matmul_dag_dense(self._tmp, Um, out=dLm, scale=g)

        # second order terms for lamb shift
        if self._with_lamb:
            dYp, dYm = dY
            phase = np.exp(2j*np.angle(g))
            _data.matmul_dense(dLp, Lp, out=dYp, scale=(2 * phase))
            _data.matmul_dense(dLm, Lm, out=dYm, scale=(-2 / phase))

        return _derr

    def L(self, t):
        if t != self.t:
            self.compute(t)
        return Qobj(self._L, dims=self.H._dims, dtype=self.dtype)

    def lamb_shift(self, t):
        if not self._with_lamb:
            raise RuntimeError("ULOP was created with lamb_shift=False.")
        if t != self.t:
            self.compute(t)
        return Qobj(self._lamb, dims=self.H._dims, dtype=self.dtype)

    def compute(self, t):
        prev = self._initial_state()
        self.t = t
        self._integrator.set_state(0, prev)
        t_scale = self._t_scale
        tol = self._conv_tol

        diff = np.inf
        s = 0
        # TODO: tol should scale with state size and use relative scale
        while diff > tol and s < self._t_max:
            s += t_scale
            _, state = self._integrator.integrate(s)
            diff = np.linalg.norm(
                state.to_array()[:, 2:] - prev.to_array()[:, 2:], 2
            )
            prev = state

        _, _, Lp, Lm, *Ys = split_dense(state, self.size)
        self._L = Lp + Lm
        if self._with_lamb:
            Yp, Ym = Ys
            LL = (
                (Lp.adjoint() + Lm.adjoint()) @ (-Lp + Lm) + (Yp + Ym)
            ) * -0.5j
            self._lamb = (LL + LL.adjoint()) / 2

        if self.dtype is None:
            # If H is diagonal, the sparcity of X is kept
            fill = _data.dense.nnz(self._L) / self.size**2
            if fill >= 0.5:
                self.dtype = _data.Dense
            else:
                self.dtype = self.X.dtype
