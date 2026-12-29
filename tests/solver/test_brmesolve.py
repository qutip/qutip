import pytest
import numpy as np
import qutip
from qutip.solver.brmesolve import brmesolve
from qutip.core.environment import (
    DrudeLorentzEnvironment, LorentzianEnvironment
)


def pauli_spin_operators():
    return [qutip.sigmax(), qutip.sigmay(), qutip.sigmaz()]


_simple_qubit_gamma = 0.25
coeff = qutip.coefficient(lambda t, w: _simple_qubit_gamma * (w >= 0),
                          args={'w': 0})
_m_c_op = np.sqrt(_simple_qubit_gamma) * qutip.sigmam()
_z_c_op = np.sqrt(_simple_qubit_gamma) * qutip.sigmaz()
_x_a_op = [qutip.sigmax(), coeff]


@pytest.mark.parametrize("me_c_ops, brme_c_ops, brme_a_ops", [
    pytest.param([_m_c_op], [], [_x_a_op], id="me collapse-br coupling"),
    pytest.param([_m_c_op], [_m_c_op], [], id="me collapse-br collapse"),
    pytest.param([_m_c_op, _z_c_op], [_z_c_op], [_x_a_op],
                 id="me collapse-br collapse-br coupling"),
])
def test_simple_qubit_system(me_c_ops, brme_c_ops, brme_a_ops):
    """
    Test that the BR solver handles collapse and coupling operators correctly
    relative to the standard ME solver.
    """
    delta = 0.0
    epsilon = 0.5 * 2 * np.pi
    e_ops = pauli_spin_operators()
    H = delta * 0.5 * qutip.sigmax() + epsilon * 0.5 * qutip.sigmaz()
    psi0 = (2 * qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    times = np.linspace(0, 10, 100)
    me = qutip.mesolve(H, psi0, times, c_ops=me_c_ops, e_ops=e_ops)
    opt = {"tensor_type": "dense"}
    brme = brmesolve(
        H, psi0, times,
        a_ops=brme_a_ops, c_ops=brme_c_ops,
        e_ops=e_ops, options=opt
    )
    for me_expectation, brme_expectation in zip(me.expect, brme.expect):
        np.testing.assert_allclose(me_expectation, brme_expectation, atol=1e-2)


def _harmonic_oscillator_spectrum_frequency(n_th, w0, kappa):
    if n_th == 0:
        return lambda w: kappa * (w >= 0)

    w_th = w0 / np.log(1 + 1/n_th)

    def f(t, w):
        scale = np.exp(w / w_th) if w < 0 else 1
        return (n_th + 1) * kappa * scale
    return f


def _harmonic_oscillator_c_ops(n_th, kappa, dimension):
    a = qutip.destroy(dimension)
    if n_th == 0:
        return [np.sqrt(kappa) * a]
    return [np.sqrt(kappa * (n_th+1)) * a, np.sqrt(kappa * n_th) * a.dag()]


@pytest.mark.parametrize("n_th", [0, 0.15])
def test_harmonic_oscillator(n_th):
    N = 10
    w0 = 1.0 * 2*np.pi
    g = 0.05 * w0
    kappa = 0.15
    S_w = _harmonic_oscillator_spectrum_frequency(n_th, w0, kappa)

    a = qutip.destroy(N)
    H = w0*a.dag()*a + g*(a+a.dag())
    psi0 = (qutip.basis(N, 4) + qutip.basis(N, 2) + qutip.basis(N, 0)).unit()
    psi0 = qutip.ket2dm(psi0)
    times = np.linspace(0, 20, 1000)

    c_ops = _harmonic_oscillator_c_ops(n_th, kappa, N)
    a_ops = [[a + a.dag(), S_w]]
    e_ops = [a.dag()*a, a+a.dag()]

    me = qutip.mesolve(H, psi0, times, c_ops, e_ops=e_ops)
    brme = brmesolve(H, psi0, times, a_ops, e_ops=e_ops)
    for me_expectation, brme_expectation in zip(me.expect, brme.expect):
        np.testing.assert_allclose(me_expectation, brme_expectation, atol=1e-2)

    num = qutip.num(N)
    me_num = qutip.expect(num, me.states)
    brme_num = qutip.expect(num, brme.states)
    np.testing.assert_allclose(me_num, brme_num, atol=1e-2)


def test_jaynes_cummings_zero_temperature_spectral_callable():
    """
    brmesolve: Jaynes-Cummings model, zero temperature
    """
    N = 10
    a = qutip.tensor(qutip.destroy(N), qutip.qeye(2))
    sp = qutip.tensor(qutip.qeye(N), qutip.sigmap())
    psi0 = qutip.ket2dm(qutip.tensor(qutip.basis(N, 1), qutip.basis(2, 0)))
    kappa = 0.05
    a_ops = [(a + a.dag(), lambda w: kappa * (w >= 0))]
    e_ops = [a.dag()*a, sp.dag()*sp]

    w0 = 1.0 * 2*np.pi
    g = 0.05 * 2*np.pi
    times = np.linspace(0, 2 * 2*np.pi / g, 1000)

    c_ops = [np.sqrt(kappa) * a]
    H = w0*a.dag()*a + w0*sp.dag()*sp + g*(a+a.dag())*(sp+sp.dag())

    me = qutip.mesolve(H, psi0, times, c_ops, e_ops=e_ops)
    brme = brmesolve(H, psi0, times, a_ops, e_ops=e_ops)
    for me_expectation, brme_expectation in zip(me.expect, brme.expect):
        # Accept 5% error.
        np.testing.assert_allclose(me_expectation, brme_expectation, atol=5e-2)


def test_tensor_system():
    """
    brmesolve: Check for #572 bug.
    """
    w1, w2, w3 = 1, 2, 3
    gamma2, gamma3 = 0.1, 0.1
    id2 = qutip.qeye(2)

    # Hamiltonian for three uncoupled qubits
    H = (w1/2. * qutip.tensor(qutip.sigmaz(), id2, id2)
         + w2/2. * qutip.tensor(id2, qutip.sigmaz(), id2)
         + w3/2. * qutip.tensor(id2, id2, qutip.sigmaz()))

    # White noise
    S2 = qutip.coefficient(lambda t, w: gamma2, args={'w': 0})
    S3 = qutip.coefficient(lambda t, w: gamma3, args={'w': 0})

    qubit_2_x = qutip.tensor(id2, qutip.sigmax(), id2)
    qubit_3_x = qutip.tensor(id2, id2, qutip.sigmax())

    # Initial state : first qubit is excited
    grnd2 = qutip.sigmam() * qutip.sigmap()  # 2x2 ground
    exc2 = qutip.sigmap() * qutip.sigmam()   # 2x2 excited state
    ini = qutip.tensor(exc2, grnd2, grnd2)   # Full system

    # Projector on the excited state of qubit 1
    proj_up1 = qutip.tensor(exc2, id2, id2)
    times = np.linspace(0, 10./gamma3, 1000)

    sol = brmesolve(H, ini, times, [[qubit_2_x, S2], [qubit_3_x, S3]],
                    e_ops=[proj_up1]).expect[0]

    np.testing.assert_allclose(sol, np.ones_like(times))


def test_solver_accepts_list_hamiltonian():
    """
    brmesolve: input list of Qobj
    """
    delta = 0.0 * 2 * np.pi
    epsilon = 0.5 * 2 * np.pi
    gamma = 0.25
    c_ops = [np.sqrt(gamma) * qutip.sigmam()]
    e_ops = pauli_spin_operators()
    H = [delta * 0.5 * qutip.sigmax(), epsilon * 0.5 * qutip.sigmaz()]
    psi0 = (2 * qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    times = np.linspace(0, 10, 100)
    me = qutip.mesolve(H, psi0, times, c_ops=c_ops, e_ops=e_ops).expect
    brme = brmesolve(H, psi0, times, [], e_ops=e_ops, c_ops=c_ops).expect
    for me_expectation, brme_expectation in zip(me, brme):
        np.testing.assert_allclose(me_expectation, brme_expectation, atol=1e-8)


def test_jaynes_cummings_zero_temperature_spectral_str():
    N = 10
    a = qutip.tensor(qutip.destroy(N), qutip.qeye(2))
    sp = qutip.tensor(qutip.qeye(N), qutip.sigmap())
    psi0 = qutip.ket2dm(qutip.tensor(qutip.basis(N, 1), qutip.basis(2, 0)))
    kappa = 0.05
    a_ops = [[(a + a.dag()), f"{kappa} * (w >= 0)"]]
    e_ops = [a.dag()*a, sp.dag()*sp]

    w0 = 1.0 * 2*np.pi
    g = 0.05 * 2*np.pi
    times = np.linspace(0, 2 * 2*np.pi / g, 1000)

    c_ops = [np.sqrt(kappa) * a]
    H = w0*a.dag()*a + w0*sp.dag()*sp + g*(a+a.dag())*(sp+sp.dag())

    me = qutip.mesolve(H, psi0, times, c_ops, e_ops=e_ops)
    brme = brmesolve(H, psi0, times, a_ops, e_ops=e_ops)
    for me_expectation, brme_expectation in zip(me.expect, brme.expect):
        # Accept 5% error.
        np.testing.assert_allclose(me_expectation, brme_expectation, atol=5e-2)


def _mixed_string(kappa, _):
    return f"{kappa} * exp(-t) * (w >= 0)", "1"


def _separate_strings(kappa, _):
    return (f"{kappa} * (w >= 0)", "exp(-t/2)")


def _string_w_interpolating_t(kappa, times):
    spline = qutip.coefficient(np.exp(-times/2), tlist=times)
    return (f"{kappa} * (w >= 0)", spline)


@pytest.mark.slow
@pytest.mark.parametrize("time_dependence_tuple", [
    _mixed_string,
    _separate_strings,
    _string_w_interpolating_t,
])
def test_time_dependence_tuples(time_dependence_tuple):
    N = 10
    a = qutip.destroy(N)
    H = a.dag()*a
    psi0 = qutip.basis(N, 9)
    times = np.linspace(0, 10, 100)
    kappa = 0.2
    spectra, coeff = time_dependence_tuple(kappa, times)
    a_ops = [[qutip.QobjEvo([a + a.dag(), coeff]), spectra]]
    exact = 9 * np.exp(-kappa * (1 - np.exp(-times)))
    brme = brmesolve(H, psi0, times, a_ops, e_ops=[a.dag()*a])
    assert np.mean(np.abs(brme.expect[0] - exact) / exact) < 1e-5


def test_time_dependent_spline_in_c_ops():
    N = 10
    a = qutip.destroy(N)
    H = a.dag()*a
    psi0 = qutip.basis(N, 9)
    times = np.linspace(0, 10, 100)
    kappa = 0.2
    exact = 9 * np.exp(-2 * kappa * (1 - np.exp(-times)))
    spectra, coeff = _string_w_interpolating_t(kappa, times)
    a_ops = [[qutip.QobjEvo([a + a.dag(), coeff]), spectra]]
    collapse_points = np.sqrt(kappa) * np.exp(-0.5*times)
    c_ops = [[a, qutip.coefficient(collapse_points, tlist=times)]]
    brme = brmesolve(H, psi0, times, a_ops, e_ops=[a.dag()*a], c_ops=c_ops)
    assert np.mean(np.abs(brme.expect[0] - exact) / exact) < 1e-5


@pytest.mark.slow
def test_nonhermitian_e_ops(random_generator):
    N = 5
    a = qutip.destroy(N)
    coefficient = random_generator.random() + 1j * random_generator.random()
    H = a.dag()*a + coefficient*a + np.conj(coefficient)*a.dag()
    H_brme = [[H, '1']]
    psi0 = qutip.basis(N, 2)
    times = np.linspace(0, 10, 10)
    me = qutip.mesolve(H, psi0, times, c_ops=[], e_ops=[a]).expect[0]
    brme = brmesolve(H_brme, psi0, times, a_ops=[], e_ops=[a]).expect[0]
    np.testing.assert_allclose(me, brme, atol=1e-4)


@pytest.mark.slow
def test_result_states(random_generator):
    N = 5
    a = qutip.destroy(N)
    coefficient = random_generator.random() + 1j * random_generator.random()
    H = a.dag()*a + coefficient*a + np.conj(coefficient)*a.dag()
    H_brme = [[H, '1']]
    psi0 = qutip.fock_dm(N, 2)
    times = np.linspace(0, 10, 10)
    me = qutip.mesolve(H, psi0, times).states
    brme = brmesolve(H_brme, psi0, times).states
    assert max(np.abs((me_state - brme_state).full()).max()
               for me_state, brme_state in zip(me, brme)) < 1e-5


@pytest.mark.slow
def test_hamiltonian_taking_arguments():
    N = 10
    w0 = 1.0 * 2*np.pi
    g = 0.75 * 2*np.pi
    kappa = 0.05
    a = qutip.tensor(qutip.destroy(N), qutip.qeye(2))
    sp = qutip.tensor(qutip.qeye(N), qutip.sigmap())
    psi0 = qutip.tensor(qutip.basis(N, 1), qutip.basis(2, 0))
    psi0 = qutip.ket2dm(psi0)
    times = np.linspace(0, 5 * 2*np.pi / g, 1000)

    a_ops = [[(a + a.dag()), f"{kappa}*(w > 0)"]]
    e_ops = [a.dag()*a, sp.dag()*sp]

    H = w0*a.dag()*a + w0*sp.dag()*sp + g*(a+a.dag())*(sp+sp.dag())
    args = {'ii': 1}

    no_args = brmesolve(H, psi0, times, a_ops, e_ops=e_ops)
    args = brmesolve([[H, 'ii']], psi0, times, a_ops, e_ops=e_ops, args=args)
    for arg, no_arg in zip(args.expect, no_args.expect):
        np.testing.assert_allclose(arg, no_arg, atol=1e-10)


def test_feedback():
    N = 10
    tol = 1e-4
    psi0 = qutip.basis(N, 7)
    a = qutip.destroy(N)
    H = qutip.QobjEvo(qutip.num(N))
    a_op = (
        qutip.QobjEvo(a + a.dag()),
        qutip.coefficient("(A.real - 4)*(w > 0)", args={"A": 7.+0j, "w": 0.})
    )
    solver = qutip.BRSolver(H, [a_op])
    result = solver.run(
        psi0, np.linspace(0, 3, 31), e_ops=[qutip.num(N)],
        args={"A": qutip.BRSolver.ExpectFeedback(qutip.num(N))}
    )
    assert np.all(result.expect[0] > 4. - tol)


@pytest.mark.parametrize("lam,gamma,beta", [(0.05, 1, 1), (0.1, 5, 2)])
def test_accept_environment(lam, gamma, beta):
    DL = (
        f"2 * pi * 2.0 * {lam} / (pi * {gamma} * {beta}) if (w==0) else "
        f"2 * pi * (2.0 * {lam} * {gamma} * w / (pi * (w**2 + {gamma}**2))) "
        f"* ((1 / (exp(w * {beta}) - 1)) + 1)"
    )
    H = 0.5 * qutip.sigmax()
    psi0 = (2 * qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    times = np.linspace(0, 10, 100)
    resultBR_str = brmesolve(
        H, psi0, times,
        a_ops=[[qutip.sigmaz(), DL]],
        e_ops=[qutip.sigmaz()]
    )
    env = DrudeLorentzEnvironment(T=1/beta, lam=lam, gamma=gamma)
    resultBR_env = brmesolve(
        H, psi0, times,
        a_ops=[[qutip.sigmaz(), env]],
        e_ops=[qutip.sigmaz()]
    )
    assert np.allclose(resultBR_env.expect[0], resultBR_str.expect[0])


@pytest.mark.parametrize("e1", [-1.5, -1, 0, 1, 1.5])
def test_fermionic_environment(e1):
    T = 0.025851991
    mu_L = 1.
    mu_R = -1.
    gamma = 0.01
    W = 4.0

    env_L = LorentzianEnvironment(T, mu_L, gamma, W)
    env_R = LorentzianEnvironment(T, mu_R, gamma, W)

    d1 = qutip.destroy(2)
    H = e1 * d1.dag() * d1
    psi0 = (2 * qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    times = np.linspace(0, 10, 100)

    resultBR_env = brmesolve(
        H, psi0, times,
        a_ops=[[d1.dag(), env_L], [d1.dag(), env_R]],
        e_ops=[qutip.sigmaz()]
    )

    def RC_bath_sec(a, H_sys, env):
        all_energy, all_state = H_sys.eigenstates()
        Nmax = len(all_energy)
        col_list = []
        proj = [all_state[j] @ all_state[j].dag() for j in range(Nmax)]

        for j in range(Nmax):
            for k in range(Nmax):
                delE = (all_energy[j] - all_energy[k])

                A = proj[j] @ a.dag() @ proj[k]
                rate = env.power_spectrum_plus(delE)
                if rate > 0:
                    col_list.append(np.sqrt(rate) * A)

                A = proj[j] @ a @ proj[k]
                rate = env.power_spectrum_minus(-delE)
                if rate > 0:
                    col_list.append(np.sqrt(rate) * A)

        return qutip.liouvillian(0 * H_sys, col_list)

    RL = RC_bath_sec(d1, H, env_L)
    RR = RC_bath_sec(d1, H, env_R)
    R = qutip.liouvillian(H) + RL + RR

    resultME = qutip.mesolve(R, psi0, times, e_ops=[qutip.sigmaz()])
    np.testing.assert_allclose(resultBR_env.expect[0], resultME.expect[0])


def test_brsolver_run_args_spectra():
    tlist = np.linspace(0.0, 4.0, 11)
    psi0 = qutip.basis(2, 1)
    n_op = qutip.num(2)
    H = 0.5 * qutip.sigmaz()

    spec = qutip.coefficient(
        lambda t, w=0, g=1.0: g * (w > 0), args={"w": 0, "g": 1.0}
    )
    solver = qutip.BRSolver(H, a_ops=[(qutip.sigmax(), spec)])
    res = solver.run(psi0, tlist, e_ops=[n_op], args={"g": 2.0})

    spec_ref = qutip.coefficient(
        lambda t, w=0: 2.0 * (w > 0), args={"w": 0}
    )
    ref = brmesolve(H, psi0, tlist, a_ops=[(qutip.sigmax(), spec_ref)], e_ops=[n_op])
    np.testing.assert_allclose(res.expect[0], ref.expect[0], atol=1e-10)


@pytest.mark.parametrize("sec_cutoff", [0.1, -1])
def test_brmesolve_large_eigenbasis_factorization(sec_cutoff):
    """
    Verify that BRSolver's eigenbasis-factored RHS for N > 8 matches explicit
    Fock-basis evolution to machine/ODE precision, including mixed constant and
    time-dependent operators, c_ops, and matrix-format integrators (expm).
    """
    L = 4  # N = 16 > 8
    sx, sz, sm = [], [], []
    for i in range(L):
        ops = [qutip.qeye(2)] * L
        ops[i] = qutip.sigmax()
        sx.append(qutip.tensor(ops))
        ops[i] = qutip.sigmaz()
        sz.append(qutip.tensor(ops))
        ops[i] = qutip.sigmam()
        sm.append(qutip.tensor(ops))

    H = sum(0.4 * sz[i] for i in range(L))
    for i in range(L - 1):
        H += 0.7 * (sx[i] * sx[i + 1] + 0.5 * sz[i] * sz[i + 1])

    ohmic = lambda w: 0.05 * w / (1 - np.exp(-w / 0.5)) if abs(w) > 1e-12 else 0.025
    spec = qutip.core.blochredfield.SpectraCoefficient(qutip.coefficient(ohmic))
    a_ops = [(sx[0], spec), (sx[2], spec)]
    c_ops = [np.sqrt(0.02) * sm[1]]
    psi0 = qutip.tensor([qutip.basis(2, i % 2) for i in range(L)])
    tlist = np.linspace(0, 2.0, 11)
    e_ops = [sz[0], sz[3]]

    # Compare BRSolver (uses _EigenBasisSuperElement) against explicit Fock R
    solver = qutip.BRSolver(H, a_ops, c_ops=c_ops, sec_cutoff=sec_cutoff)
    assert solver.rhs.isconstant
    res_br = solver.run(psi0, tlist, e_ops=e_ops)

    R_fock = qutip.bloch_redfield_tensor(
        H, a_ops, c_ops=c_ops, sec_cutoff=sec_cutoff, fock_basis=True
    )
    res_me = qutip.mesolve(R_fock, psi0, tlist, e_ops=e_ops)

    for exp_br, exp_me in zip(res_br.expect, res_me.expect):
        np.testing.assert_allclose(exp_br, exp_me, rtol=1e-12, atol=1e-12)

    # Verify rhs(0) materializes the exact Fock-basis tensor
    np.testing.assert_allclose(
        solver.rhs(0).full(), R_fock.full(), rtol=1e-12, atol=1e-12
    )

    # Verify start/step and alternative integrator ('vern7') work on constant BRSolver
    solver.start(psi0, tlist[0])
    stepped = solver.step(tlist[1])
    res_states = solver.run(psi0, tlist[:2])
    np.testing.assert_allclose(
        stepped.full(), res_states.states[1].full(), rtol=1e-12, atol=1e-12
    )
    res_vern = brmesolve(
        H, psi0, tlist[:3], a_ops, c_ops=c_ops, sec_cutoff=sec_cutoff,
        e_ops=e_ops, options={"method": "vern7"}
    )
    for exp_vern, exp_br in zip(res_vern.expect, res_br.expect):
        np.testing.assert_allclose(exp_vern, exp_br[:3], rtol=1e-5, atol=1e-6)


def test_brmesolve_mixed_const_and_td_a_ops_large():
    """Verify mixed constant and time-dependent a_ops for N > 8."""
    N = 10
    a = qutip.destroy(N)
    H = a.dag() * a + 0.1 * (a + a.dag())
    psi0 = qutip.basis(N, 3)
    tlist = np.linspace(0, 1.0, 6)
    spec = lambda w: 0.05 * (w > 0)
    a_ops = [
        (a + a.dag(), spec),
        (qutip.QobjEvo([a + a.dag(), "exp(-t)"]), "0.02 * (w > 0)"),
    ]
    res = brmesolve(H, psi0, tlist, a_ops, e_ops=[a.dag() * a])
    R_fock = qutip.bloch_redfield_tensor(
        H,
        [
            (a + a.dag(), spec),
            (qutip.QobjEvo([a + a.dag(), "exp(-t)"]), "0.02 * (w > 0)"),
        ],
        fock_basis=True,
    )
    ref = qutip.mesolve(R_fock, psi0, tlist, e_ops=[a.dag() * a])
    np.testing.assert_allclose(res.expect[0], ref.expect[0], rtol=1e-12, atol=1e-12)


def test_eigenbasis_rhs_algebra_large():
    """Verify scalar mul, dag, conj, trans, and linear_map on BRSolver.rhs (N > 8)."""
    N = 10
    a = qutip.destroy(N)
    H = a.dag() * a + 0.1 * (a + a.dag())
    spec = qutip.coefficient(lambda t, w: 0.05 * (w > 0), args={"w": 0})
    a_ops = [(a + a.dag(), spec)]

    solver = qutip.BRSolver(H, a_ops)
    R_ref = qutip.bloch_redfield_tensor(H, a_ops, fock_basis=True)

    # Scalar multiplication (left, right, complex) and matmul action
    rho = qutip.operator_to_vector(qutip.ket2dm(qutip.basis(N, 2)))
    for c in (2.0, -0.5, 1.5 - 0.75j):
        rhs_l = solver.rhs * c
        rhs_r = c * solver.rhs
        np.testing.assert_allclose(rhs_l(0).full(), (R_ref * c).full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rhs_r(0).full(), (c * R_ref).full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            rhs_l.matmul_data(0, rho.data).to_array(),
            (R_ref * c * rho).full(),
            rtol=1e-12,
            atol=1e-12,
        )

    # Antilinear and linear maps (including after complex scalar multiplication)
    scaled_rhs = solver.rhs * (1.2 + 0.4j)
    scaled_ref = R_ref * (1.2 + 0.4j)
    np.testing.assert_allclose(
        scaled_rhs.dag()(0).full(), scaled_ref.dag().full(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        scaled_rhs.conj()(0).full(), scaled_ref.conj().full(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        scaled_rhs.trans()(0).full(), scaled_ref.trans().full(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        solver.rhs.dag()(0).full(), R_ref.dag().full(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        solver.rhs.linear_map(lambda q: q.trans())(0).full(),
        R_ref.trans().full(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_brmesolve_parameterized_qobjevo_spectra_large():
    """Verify parameterized QobjEvo spectra update via args on N > 8."""
    N = 10
    a = qutip.destroy(N)
    H = a.dag() * a + 0.1 * (a + a.dag())
    psi0 = qutip.basis(N, 3)
    tlist = np.linspace(0, 1.0, 6)

    const_spec = qutip.coefficient(lambda t, w: 0.02 * (w > 0), args={"w": 0})
    param_spec = qutip.coefficient(
        lambda t, w, gamma: gamma * (w > 0), args={"w": 0, "gamma": 0.05}
    )

    # Mixed constant a_op (uses _EigenBasisSuperElement) + parameterized QobjEvo a_op
    a_ops = [
        (a + a.dag(), const_spec),
        (qutip.QobjEvo(a + a.dag()), param_spec),
    ]
    solver = qutip.BRSolver(H, a_ops)

    res_g1 = solver.run(psi0, tlist, e_ops=[a.dag() * a], args={"gamma": 0.05})
    res_g2 = solver.run(psi0, tlist, e_ops=[a.dag() * a], args={"gamma": 0.30})

    # Larger decay rate gamma must produce faster population decay
    assert res_g2.expect[0][-1] < res_g1.expect[0][-1] - 0.05

    # Verify exact match with explicit Fock-basis tensor for gamma=0.30
    ref_spec = qutip.coefficient(lambda t, w: 0.30 * (w > 0), args={"w": 0})
    R_ref = qutip.bloch_redfield_tensor(
        H, [(a + a.dag(), const_spec), (a + a.dag(), ref_spec)], fock_basis=True
    )
    ref = qutip.mesolve(R_ref, psi0, tlist, e_ops=[a.dag() * a])
    np.testing.assert_allclose(res_g2.expect[0], ref.expect[0], rtol=1e-12, atol=1e-12)
