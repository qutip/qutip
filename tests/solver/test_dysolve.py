from qutip.solver.dysolve import Dysolve, dysolve_propagator, dysolve
from qutip.solver import propagator, sesolve
from qutip.solver.cy.dysolve import cy_compute_integrals
from qutip import (
    sigmax,
    sigmay,
    sigmaz,
    basis,
    qeye,
    qeye_like,
    tensor,
    enr_destroy,
    destroy,
    CoreOptions,
    rand_herm,
    rand_unitary,
    coefficient,
    Coefficient,
    QobjEvo,
    Qobj,
    num,
)
from scipy.special import factorial
import numpy as np
import pytest


@pytest.mark.parametrize("eff_omega", [-10.0, -1.0, -0.1, 0.1, 1.0, 10.0])
@pytest.mark.parametrize("dt", [-10.0, -1.0, -0.1, 0.1, 1.0, 10.0])
@pytest.mark.parametrize(
    "ws, answer",
    [
        # First part of tuple is "ws", second part is "answer"
        (np.array([0.0]), lambda _, dt: dt),
        (np.array([1e-12]), lambda _, dt: dt),
        (
            lambda eff_omega: np.array([eff_omega]),
            lambda eff_omega, dt: (-1j / eff_omega)
            * (np.exp(1j * eff_omega * dt) - 1),
        ),
        (
            np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
            lambda _, dt: (dt**5) / factorial(5),
        ),
        (
            np.array([1e-12, 1e-12, 1e-12]),
            lambda _, dt: (dt**3) / factorial(3),
        ),
        (
            lambda eff_omega: np.array([eff_omega, 0.0]),
            lambda eff_omega, dt: (-1j / eff_omega)
            * ((-1j / eff_omega) * (np.exp(1j * eff_omega * dt) - 1) - dt),
        ),
        (
            lambda eff_omega: np.array([0.0, eff_omega]),
            lambda eff_omega, dt: (-1j * dt / eff_omega)
            * np.exp(1j * eff_omega * dt)
            - ((1j / eff_omega) ** 2) * (np.exp(1j * eff_omega * dt) - 1),
        ),
    ],
)
def test_integrals_1(eff_omega, dt, ws, answer):
    if callable(ws):
        ws = ws(eff_omega)
    if callable(answer):
        answer = answer(eff_omega, dt)

    integrals = cy_compute_integrals(ws, dt)

    assert np.isclose(integrals, answer, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("eff_omega_1", [-25.0, -5.0, -0.5, 0.5, 5.0, 25.0])
@pytest.mark.parametrize("eff_omega_2", [-25.0, -5.0, -0.5, 0.5, 5.0, 25.0])
@pytest.mark.parametrize("dt", [-10.0, -1.0, -0.1, 0.1, 1.0, 10.0])
def test_integrals_2(eff_omega_1, eff_omega_2, dt):
    ws = np.array([eff_omega_1, eff_omega_2])
    integrals = cy_compute_integrals(ws, dt)

    if eff_omega_1 + eff_omega_2 == 0:
        answer = (-1j * dt / eff_omega_1) + (
            np.exp(1j * eff_omega_2 * dt) - 1
        ) / (eff_omega_1 * eff_omega_2)
    else:
        exp_1 = np.exp(1j * (eff_omega_1 + eff_omega_2) * dt)
        exp_2 = np.exp(1j * eff_omega_2 * dt)
        answer = -(exp_1 - 1) / (eff_omega_1 * (eff_omega_1 + eff_omega_2)) + (
            exp_2 - 1
        ) / (eff_omega_1 * eff_omega_2)

    assert np.isclose(integrals, answer, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("H_0", [
    sigmay(),
    tensor(sigmax(), sigmaz()),
    tensor(sigmax(), sigmaz()) + tensor(qeye(2), sigmay()),
])
@pytest.mark.parametrize("t_i, t_f", [
    (0, 0.1),
    (0, -1),
    (-0.5, 0.5),
    (1, -1),
])
@pytest.mark.parametrize(
    "options",
    [{"order": 6}, {"order": 0, "eigen":True}],
    ids=["high_order", "eigen"]
)
def test_zeroth_order(H_0, t_i, t_f, options):
    # self.X and self.omega don't matter
    dysolve = Dysolve(H_0, [], options=options)
    U = dysolve.propagator(t_f, t_i)

    exp = (-1j * H_0 * (t_f - t_i)).expm()

    with CoreOptions(atol=1e-8, rtol=1e-8):
        assert U == exp


@pytest.mark.parametrize("t_i, t_f", [(1.0, 2.05), (0.5, 1.55), (-2.0, -0.95)])
def test_propagator_from_zero_after_other_start(t_i, t_f):
    # A propagator from t_i != 0 must not be reused for one starting at 0.
    H_0 = sigmaz()
    drives = [(sigmax(), 5.0)]
    options = {"order": 6, "step_size": 0.1}

    dysolve = Dysolve(H_0, drives, options=options)
    dysolve.propagator(t_i + 1.0, t_i)
    U = dysolve.propagator(t_f)

    expected = Dysolve(H_0, drives, options=options).propagator(t_f)
    with CoreOptions(atol=1e-10, rtol=1e-10):
        assert U == expected


def _drive2QobjEvo(drive):
    if not isinstance(drive, dysolve.Drive):
        drive = dysolve.Drive(*drive)
    oper, w, form, coeff = drive
    funcs = {
        "cos": lambda t: np.cos(w * t),
        "sin": lambda t: np.sin(w * t),
        "exp": lambda t: np.exp(1j * w * t),
    }
    drive_func = coefficient(funcs[form])
    if isinstance(coeff, Coefficient):
        drive_func = drive_func * coeff
    elif coeff is not None:
        oper = oper * coeff
    return QobjEvo([oper, drive_func])


@pytest.mark.parametrize("H_0", [sigmax(), sigmaz()])
@pytest.mark.parametrize("X", [sigmay(), sigmaz()])
@pytest.mark.parametrize("t", [
    -0.1, -0.075, -0.025, 0, 0.075, 0.15,
    [0, 0.25, 0.5], [0, -0.25, -0.5], [-0.1, 0, 0.1]
])
@pytest.mark.parametrize("omega", [0, 1, 2, 10])
def test_2x2_propagators(H_0, X, t, omega):
    # Dysolve
    options = {"order": 4, "step_size": 0.05}
    drive = (X, omega)
    U = dysolve_propagator(H_0, [drive], t, options=options)

    H = H_0 + _drive2QobjEvo(drive)
    prop = propagator(H, t, options={"atol": 1e-10, "rtol": 1e-8})

    with CoreOptions(atol=1e-10, rtol=1e-6):
        assert U == prop

    if isinstance(U, Qobj):
        assert H_0._dims == U._dims


@pytest.mark.parametrize("H_0", [
    tensor(sigmaz(), qeye(2)),
    tensor(sigmax(), sigmaz()) + tensor(qeye(2), sigmay()),
])
@pytest.mark.parametrize("X", [
    tensor(sigmaz(), qeye(2)),
    tensor(sigmaz(), sigmax()) + tensor(sigmay(), qeye(2)),
])
@pytest.mark.parametrize("omega", [1, 2, 10])
@pytest.mark.parametrize("t_f", [1, -1])
def test_4x4_propagators(H_0, X, omega, t_f):
    options = {"order": 3, "step_size": 0.01, "eigen": True, "polar": True}
    drive = (X, omega)
    U = dysolve_propagator(H_0, [drive], t_f, options=options)

    H = H_0 + _drive2QobjEvo(drive)
    prop = propagator(H, t_f, options={"atol": 1e-10, "rtol": 1e-8})

    with CoreOptions(atol=1e-8, rtol=1e-5):
        assert U == prop

    assert H_0._dims == U._dims


@pytest.mark.parametrize("omega", [0, 0.5, 1, 2, 100])
@pytest.mark.parametrize("t_f", [1, -1])
def test_enr_propagators(omega, t_f):
    a, b = enr_destroy([2, 2], 1)
    X = (a + a.dag()) + (b + b.dag())
    H_0 = (a.dag() @ a) + (b.dag() @ b)
    test_4x4_propagators(H_0, X, omega, t_f)


@pytest.fixture(params=[
    pytest.param(lambda _: num(6), id='diag'),
    pytest.param(
        lambda rng: rand_herm(6, density=0.7, seed=rng), id='non-diag'
    ),
])
def H0(request):
    return request.param


@pytest.mark.parametrize("formats", [
    ["cos"], ["sin"], ["sin", "cos"], ["exp", "exp"]
])
def test_drive_formats(H0, formats, random_generator):
    H = H0(random_generator)
    if len(formats) == 1:
        drives = [(rand_herm(6, seed=random_generator), 100, formats[0])]
    elif formats[0] != "exp":
        drives = [
            (rand_herm(6, seed=random_generator), 100, formats[0]),
            (rand_herm(6, seed=random_generator), -200, formats[1]),
        ]
    else:
        op = rand_herm(6, seed=random_generator) @ destroy(6)
        drives = [(op, 100, "exp"), (op.dag(), -100, "exp")]

    dy_instance = Dysolve(H, drives, options={"eigen": True})

    for drive in drives:
        H += _drive2QobjEvo(drive)

    for t in [-0.1, 0.1]:
        prop = propagator(H, t, options={"atol": 1e-10, "rtol": 1e-8})
        dy_prop = dy_instance.propagator(t)
        with CoreOptions(atol=2e-6, rtol=1e-5):
            assert dy_prop == prop


def test_non_herm_drive():
    H = num(5) + destroy(5) + destroy(5).dag()
    drives = [(destroy(5).dag(), 100, "exp")]

    dy_instance = Dysolve(H, drives, options={"order": 5})

    for drive in drives:
        H += _drive2QobjEvo(drive)

    for t in [-0.5, 0.5, -0.1, 0.1]:
        prop = propagator(H, t, options={"atol": 1e-10, "rtol": 1e-8})
        dy_prop = dy_instance.propagator(t)
        with CoreOptions(atol=1e-6, rtol=1e-5):
            assert dy_prop == prop


def test_envelopes(H0, random_generator):
    H = H0(random_generator)
    args = {"A": 1.}
    a = destroy(6)
    coeff = coefficient(lambda t, A: A*t, args=args)
    drives = [dysolve.Drive(a + a.dag(), 100, envelope=coeff)]

    dy_instance = Dysolve(H, drives, options={"step_size": 0.0001, "order": 2})
    for drive in drives:
        H += _drive2QobjEvo(drive)

    prop = propagator(H, 0.1, options={"atol": 1e-10, "rtol": 1e-8})
    dy_prop = dy_instance.propagator(0.1)
    with CoreOptions(atol=1e-6, rtol=1e-5):
        assert dy_prop == prop

    args = {"A": 5.}
    prop = propagator(H, 0.1, args=args, options={"atol": 1e-10, "rtol": 1e-8})
    dy_prop = dy_instance.propagator(0.1, args=args)
    with CoreOptions(atol=1e-6, rtol=1e-5):
        assert dy_prop == prop


def test_solve_interface(random_generator):
    H0 = rand_herm(6, density=0.5, seed=random_generator) * 0.5
    args = {"A": 1.}
    a = destroy(6)
    coeff = coefficient(lambda t, A: A, args=args)
    drives = [(a + a.dag(), 10, "sin", coeff)]
    psi0 = basis(6, 4)
    tlist = np.linspace(0, 5, 51)
    e_ops = [num(6), a + a.dag(), H0]
    res_options = {"store_states": True}
    H = H0.copy()
    for drive in drives:
        H += _drive2QobjEvo(drive)

    tol = 3e-5

    dy_results = dysolve(
        H0, drives,
        psi0, tlist,
        e_ops=e_ops, args={"A": 2.},
        options={"step_size": 0.001, "order": 3, "eigen": True, **res_options}
    )

    results = sesolve(
        H,
        psi0, tlist,
        e_ops=e_ops, args={"A": 2.},
        options=res_options,
    )
    np.testing.assert_allclose(
        dy_results.expect, results.expect, atol=tol, rtol=tol
    )

    with CoreOptions(atol=tol, rtol=tol):
        assert dy_results.states[40] == results.states[40]


@pytest.mark.parametrize("eigen", [False, True], ids=["diag", "eigen"])
@pytest.mark.parametrize("H_0", [
    sigmaz() + 0.3 * sigmax(),
    tensor(sigmaz(), qeye(2)) + 0.3 * tensor(sigmax(), sigmax()),
], ids=["2x2", "4x4"])
def test_operator_initial_state(H_0, eigen):
    X = qeye_like(H_0) - H_0
    drives = [(X, 5.0, "cos")]
    psi0 = rand_unitary(H_0.dims[0], seed=1)
    tlist = [0, 0.37, 1.0, 1.55]

    dy_results = dysolve(
        H_0, drives, psi0, tlist,
        options={"step_size": 0.1, "order": 6, "eigen": eigen},
    )
    results = sesolve(
        H_0 + _drive2QobjEvo(drives[0]), psi0, tlist,
        options={"atol": 1e-12, "rtol": 1e-12},
    )

    for dy_state, state in zip(dy_results.states, results.states):
        assert dy_state._dims == psi0._dims
        with CoreOptions(atol=1e-8, rtol=1e-8):
            assert dy_state == state


@pytest.mark.parametrize("eigen", [False, True], ids=["diag", "eigen"])
def test_non_square_initial_state(eigen):
    # Two kets evolved together, as the columns of a 4x2 operator
    H_0 = tensor(sigmaz(), qeye(2)) + 0.3 * tensor(sigmax(), sigmax())
    drive = (tensor(sigmax(), qeye(2)), 5.0, "cos")
    kets = rand_unitary([2, 2], seed=1).full()[:, :2]
    psi0 = Qobj(kets, dims=[[2, 2], [2]])
    tlist = [0, 0.37, 1.0]

    dy_results = dysolve(
        H_0, [drive], psi0, tlist,
        options={"step_size": 0.1, "order": 6, "eigen": eigen},
    )
    results = sesolve(
        H_0 + _drive2QobjEvo(drive), psi0, tlist,
        options={"atol": 1e-12, "rtol": 1e-12},
    )

    for dy_state, state in zip(dy_results.states, results.states):
        assert dy_state._dims == psi0._dims
        with CoreOptions(atol=1e-8, rtol=1e-8):
            assert dy_state == state


def test_envelopes_multiple_drives():
    H0 = sigmaz()
    c1 = coefficient(lambda t: 1.0 + 0.5 * t)
    c2 = coefficient(lambda t: 0.7 * np.cos(2.0 * t))
    drives = [
        dysolve.Drive(sigmax(), 5.0, "cos", envelope=c1),
        dysolve.Drive(sigmay(), 7.0, "sin", envelope=c2),
    ]
    dy_instance = Dysolve(H0, drives, options={"step_size": 0.001, "order": 3})

    H = H0 + sum((_drive2QobjEvo(d) for d in drives), start=QobjEvo(H0 * 0))
    prop = propagator(H, 0.1, options={"atol": 1e-10, "rtol": 1e-8})
    dy_prop = dy_instance.propagator(0.1)
    with CoreOptions(atol=1e-5, rtol=1e-5):
        assert dy_prop == prop


def test_envelopes_zero_drive_invariance():
    H0 = sigmaz()
    c1 = coefficient(lambda t: 1.0)
    c_zero = coefficient(lambda t: 0.0)
    d1 = dysolve.Drive(sigmay(), 7.0, "exp", envelope=c1)
    d2 = dysolve.Drive(sigmax(), 3.0, "exp", envelope=c_zero)

    psi0 = basis(2, 0)
    tlist = [0.0, 0.1]
    res1 = dysolve(H0, [d1], psi0, tlist, options={"order": 2})
    res2 = dysolve(H0, [d1, d2], psi0, tlist, options={"order": 2})
    with CoreOptions(atol=1e-14, rtol=1e-14):
        assert res1.states[-1] == res2.states[-1]
