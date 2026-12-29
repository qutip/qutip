import pytest
import qutip
import numpy as np
from qutip.core._brtools import matmul_var_data, _EigenBasisTransform
from qutip.core.blochredfield import brterm, bloch_redfield_tensor, brcrossterm
from qutip.core._brtensor import (
    _br_term_dense, _br_term_sparse, _br_term_data,
    _br_cterm_dense, _br_cterm_sparse, _br_cterm_data,
    _BlochRedfieldElement
)
from qutip.testing import random_data


def _make_rand_data(shape, rng):
    return random_data.random_dense(shape, True, rng)


transform = {
    0: lambda x: x,
    1: qutip.data.transpose,
    2: qutip.data.conj,
    3: qutip.data.adjoint
}


@pytest.mark.parametrize('datatype', qutip.data.to.dtypes)
@pytest.mark.parametrize('transleft', [0, 1, 2, 3],
                         ids=['', 'transpose', 'conj', 'dag'])
@pytest.mark.parametrize('transright', [0, 1, 2, 3],
                         ids=['', 'transpose', 'conj', 'dag'])
def test_matmul_var(datatype, transleft, transright, random_generator):
    shape = (5, 5)
    left = qutip.data.to(datatype, _make_rand_data(shape, random_generator))
    right = qutip.data.to(datatype, _make_rand_data(shape, random_generator))

    expected = qutip.data.matmul(
        transform[transleft](left),
        transform[transright](right),
        ).to_array()

    computed = matmul_var_data(left, right, transleft, transright).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14)


def test_eigen_transform():
    a = qutip.destroy(5)
    f = lambda t: t
    op = qutip.QobjEvo([a*a.dag(), [a+a.dag(), f]])
    eigenT = _EigenBasisTransform(op)
    evecs_qevo = eigenT.as_Qobj()

    for t in [0, 1, 1.5]:
        eigenvals, ekets = op(t).eigenstates()
        np.testing.assert_allclose(eigenvals, eigenT.eigenvalues(t),
                                   rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            np.abs(np.hstack([eket.full() for eket in ekets])),
            np.abs(eigenT.evecs(t).to_array()),
            rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(np.abs(evecs_qevo(t).full()),
                                   np.abs(eigenT.evecs(t).to_array()),
                                   rtol=1e-14, atol=1e-14)


def test_eigen_transform_ket():
    N = 5
    a = qutip.destroy(N)
    op = a*a.dag() + a + a.dag()
    eigenT = _EigenBasisTransform(qutip.QobjEvo(op))
    op_diag = qutip.qdiags(eigenT.eigenvalues(0), [0])

    state = qutip.coherent(N, 1.1)

    expected = (op @ state).full()
    computed = eigenT.from_eigbasis(
        0,
        qutip.data.matmul(op_diag.data, eigenT.to_eigbasis(0, state.data))
    ).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


def test_eigen_transform_dm():
    N = 5
    a = qutip.destroy(N)
    op = a*a.dag() + a + a.dag()
    eigenT = _EigenBasisTransform(qutip.QobjEvo(op))
    op_diag = qutip.qdiags(eigenT.eigenvalues(0), [0])

    state = qutip.coherent_dm(N, 1.1)

    expected = (op @ state).full()
    computed = eigenT.from_eigbasis(
        0,
        qutip.data.matmul(op_diag.data, eigenT.to_eigbasis(0, state.data))
    ).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


def test_eigen_transform_oper_ket():
    N = 5
    a = qutip.destroy(N)
    op = a*a.dag() + a + a.dag()
    eigenT = _EigenBasisTransform(qutip.QobjEvo(op))
    op_diag = qutip.qdiags(eigenT.eigenvalues(0), [0])

    state = qutip.operator_to_vector(qutip.coherent_dm(N, 1.1))

    expected = (qutip.spre(op) @ state).full()
    computed = eigenT.from_eigbasis(
        0,
        qutip.data.matmul(qutip.spre(op_diag).data,
                          eigenT.to_eigbasis(0, state.data))
    ).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


def test_eigen_transform_super_ops():
    N = 5
    a = qutip.destroy(N)
    op = a*a.dag() + a + a.dag()
    eigenT = _EigenBasisTransform(qutip.QobjEvo(op))
    op_diag = qutip.qdiags(eigenT.eigenvalues(0), [0])

    state = qutip.sprepost(
        qutip.coherent_dm(N, 1.1),
        qutip.thermal_dm(N, 1.1)
    )

    expected = (qutip.spre(op) @ state).full()
    computed = eigenT.from_eigbasis(
        0,
        qutip.data.matmul(qutip.spre(op_diag).data,
                          eigenT.to_eigbasis(0, state.data))
    ).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('func',
                         [_br_term_dense, _br_term_sparse, _br_term_data],
                         ids=['dense', 'sparse', 'matrix'])
@pytest.mark.parametrize('imag_coeff', [1, 1j], ids=['real', 'complex'])
def test_br_term_linbblad_comp(func, imag_coeff):
    N = 5
    a = qutip.destroy(N) + imag_coeff * qutip.destroy(N)**2 / 2
    A_op = a + a.dag()
    H = qutip.num(N)
    diag = H.eigenenergies()
    skew =  np.einsum('i,j->ji', np.ones(N), diag) - diag * np.ones((N, N))
    spectrum = (skew > 0) * 1.
    computation = func(A_op.data, spectrum, skew, 1.5).to_array()
    lindblad = qutip.lindblad_dissipator(a).full()
    np.testing.assert_allclose(computation, lindblad, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('method', ['dense', 'sparse', 'matrix'])
def test_bloch_redfield_tensor_complex_hermitian(method):
    H = qutip.sigmaz() + 0.3 * qutip.sigmax()
    A = qutip.sigmax() + qutip.sigmay()
    gamma = 0.5
    R = bloch_redfield_tensor(
        H, [(A, lambda w: gamma)], sec_cutoff=-1,
        fock_basis=True, br_computation_method=method,
    )
    expected = qutip.liouvillian(H, [np.sqrt(gamma) * A])
    np.testing.assert_allclose(R.full(), expected.full(), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, np.inf])
@pytest.mark.parametrize('spectra', [
    pytest.param(lambda skew: (skew > 0) * 1., id='pos_filter'),
    pytest.param(lambda skew: np.ones_like(skew), id='no_filter'),
    pytest.param(lambda skew: np.exp(skew)/10, id='smooth_filter'),
])
def test_br_term(cutoff, spectra):
    N = 5
    a = qutip.destroy(N) @ qutip.coherent_dm(N, 0.5) * 0.5
    A_op = a + a.dag()
    H = qutip.num(N)
    diag = H.eigenenergies()
    skew =  np.einsum('i,j->ji', np.ones(N), diag) - diag * np.ones((N, N))
    spectrum = spectra(skew)
    R_dense = _br_term_dense(A_op.data, spectrum, skew, cutoff).to_array()
    R_sparse = _br_term_sparse(A_op.data, spectrum, skew, cutoff).to_array()
    R_data = _br_term_data(A_op.data, spectrum, skew, cutoff).to_array()
    np.testing.assert_allclose(R_dense, R_sparse, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(R_dense, R_data, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_brterm(cutoff, random_generator):
    N = 5
    H = qutip.num(N)
    a = qutip.destroy(N)
    A_op = a + a.dag()
    spectra = qutip.coefficient("(w>0)*0.5", args={'w':0})
    R = brterm(H, A_op, spectra, cutoff, fock_basis=True)
    R_eigs, evecs = brterm(H, A_op, spectra, cutoff, fock_basis=False)
    assert isinstance(R, qutip.Qobj)
    assert isinstance(R_eigs, qutip.Qobj)
    assert isinstance(evecs, qutip.Qobj)
    state = qutip.operator_to_vector(qutip.rand_dm(N, seed=random_generator))
    fock_computed = R @ state
    eig_computed = R_eigs @ qutip.sprepost(evecs.dag(), evecs) @ state
    eig_computed = qutip.sprepost(evecs, evecs.dag()) @ eig_computed
    np.testing.assert_allclose(fock_computed.full(), eig_computed.full(),
                               rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_td_brterm(cutoff, random_generator):
    N = 5
    H = qutip.QobjEvo([qutip.num(N), "0.5+t**2"])
    a = qutip.destroy(N)
    A_op = qutip.QobjEvo([a + a.dag(), "t"])
    spectra = qutip.coefficient("(w>0)*0.5", args={'w':0})
    R = brterm(H, A_op, spectra, cutoff, fock_basis=True)
    R_eigs, evecs = brterm(H, A_op, spectra, cutoff, fock_basis=False)
    assert isinstance(R, qutip.QobjEvo)
    assert isinstance(R_eigs, qutip.QobjEvo)
    assert isinstance(evecs, qutip.QobjEvo)
    state = qutip.operator_to_vector(qutip.rand_dm(N, seed=random_generator))
    fock_computed = R @ state
    eig_computed = R_eigs @ qutip.sprepost(evecs.dag(), evecs) @ state
    eig_computed = qutip.sprepost(evecs, evecs.dag()) @ eig_computed
    for t in [0, 0.5, 1.0]:
        np.testing.assert_allclose(
            (R(t) @ state).full(),
            R.matmul(t, state).full(),
            rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(fock_computed(t).full(),
                                   eig_computed(t).full(),
                                   rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize(
    'func', [_br_term_sparse, _br_term_data], ids=['sparse', 'matrix']
)
@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_br_term_format(func, cutoff):
    N = 5
    a = qutip.destroy(N) + qutip.destroy(N)**2 / 2
    A_op = a + a.dag()
    H = qutip.num(N)
    diag = H.eigenenergies()
    skew =  np.einsum('i,j->ji', np.ones(N), diag) - diag * np.ones((N, N))
    spectrum = (skew > 0) * 1.
    computed = func(A_op.data, spectrum, skew, cutoff).to_array()
    expected = _br_term_dense(A_op.data, spectrum, skew, cutoff).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize(
    'func',
    [_br_cterm_dense, _br_cterm_data, _br_cterm_sparse],
    ids=['dense', 'matrix', 'sparse']
)
@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_brcrossterm_direct(func, cutoff):
    N = 5
    a = qutip.destroy(N) + qutip.destroy(N)**2 / 2
    A_op = a + a.dag()
    H = qutip.num(N)
    diag = H.eigenenergies()
    skew =  np.einsum('i,j->ji', np.ones(N), diag) - diag * np.ones((N, N))
    spectrum = (skew > 0) * 1.
    computed = func(A_op.data, A_op.data, spectrum, skew, cutoff).to_array()
    expected = _br_term_dense(A_op.data, spectrum, skew, cutoff).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_brcrossterm_comp(cutoff):
    N = 5
    a = qutip.destroy(N) + qutip.destroy(N)**2 / 2
    H = qutip.num(N)
    diag = H.eigenenergies()
    skew =  np.einsum('i,j->ji', np.ones(N), diag) - diag * np.ones((N, N))
    spectrum = (skew > 0) * 1.
    computed = _br_cterm_dense(
        a.data, a.dag().data, spectrum, skew, cutoff
    ).to_array()
    expected = _br_cterm_data(
        a.data, a.dag().data, spectrum, skew, cutoff
    ).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)
    expected = _br_cterm_sparse(
        a.data, a.dag().data, spectrum, skew, cutoff
    ).to_array()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize(
    'func',
    [_br_cterm_dense, _br_cterm_data, _br_cterm_sparse],
    ids=['dense', 'matrix', 'sparse']
)
def test_brcrossterm_complex_lindblad(func):
    N = 4
    phase = qutip.qdiags([1, np.exp(1j * 0.7), np.exp(1j * 1.9), 1], 0)
    a = phase @ qutip.destroy(N) @ phase.dag() + 0.3 * qutip.qeye(N)
    H = qutip.num(N)
    diag = H.eigenenergies()
    skew = np.einsum('i,j->ji', np.ones(N), diag) - diag * np.ones((N, N))
    spectrum = np.ones_like(skew) * 0.5
    computed = func(a.data, a.dag().data, spectrum, skew, np.inf).to_array()
    expected = qutip.lindblad_dissipator(np.sqrt(0.5) * a).full()
    np.testing.assert_allclose(computed, expected, rtol=1e-14, atol=1e-14)


def test_bloch_redfield_tensor_fermionbath():
    N = 5
    A = qutip.destroy(N)
    H = qutip.num(N)
    env = qutip.LorentzianEnvironment(0.1, 0.2, 0.3, 0.4)

    R_split = qutip.liouvillian(H)
    R_split += brcrossterm(
        H, A, A.dag(), env.power_spectrum_minus, fock_basis=True
    )
    R_split += brcrossterm(
        H, A.dag(), A, lambda w: env.power_spectrum_plus(-w), fock_basis=True
    )

    R_auto = bloch_redfield_tensor(H, [[A.dag(), env]], fock_basis=True)

    assert R_split == R_auto


@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_bloch_redfield_tensor_basis(cutoff, random_generator):
    N = 5
    H = qutip.num(N)
    a = qutip.destroy(N)
    A_op = a + a.dag()
    spectra = qutip.coefficient("(w>0) * 0.5", args={'w':0})
    R = bloch_redfield_tensor(
        H=H,
        a_ops=[(A_op, spectra)],
        c_ops=[a**2],
        sec_cutoff=cutoff,
        fock_basis=True
    )
    R_eigs, evecs = bloch_redfield_tensor(
        H=H,
        a_ops=[(A_op, spectra)],
        c_ops=[a**2],
        sec_cutoff=cutoff,
        fock_basis=False
    )
    assert isinstance(R, qutip.Qobj)
    assert isinstance(R_eigs, qutip.Qobj)
    assert isinstance(evecs, qutip.Qobj)
    state = qutip.operator_to_vector(qutip.rand_dm(N, seed=random_generator))
    fock_computed = R @ state
    eig_computed = R_eigs @ qutip.sprepost(evecs.dag(), evecs) @ state
    eig_computed = qutip.sprepost(evecs, evecs.dag()) @ eig_computed
    np.testing.assert_allclose(fock_computed.full(), eig_computed.full(),
                               rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_bloch_redfield_tensor(cutoff):
    N = 5
    H = qutip.num(N)
    a = qutip.destroy(N)
    A_op = a + a.dag()
    spectra = qutip.coefficient("(w>0) * 0.5", args={'w':0})
    R = bloch_redfield_tensor(
        H=H,
        a_ops=[(A_op, spectra)],
        c_ops=[a**2],
        sec_cutoff=cutoff,
        fock_basis=True
    )
    R_expected = qutip.liouvillian(H, [a**2])
    R_expected += brterm(H, A_op, spectra, cutoff, fock_basis=True)

    assert isinstance(R, qutip.Qobj)
    assert isinstance(R_expected, qutip.Qobj)
    np.testing.assert_allclose(R.full(), R_expected.full(),
                               rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('fock_basis', [True, False])
@pytest.mark.parametrize('cutoff', [0, 0.1, 1, 3, -1])
def test_bloch_redfield_tensor_time_dependence(cutoff, fock_basis):
    N = 3
    H = qutip.QobjEvo([qutip.num(N), "t"])
    a = qutip.QobjEvo([qutip.destroy(N), "t/2+0.5"])
    A_op = a + a.dag()
    spectra = qutip.coefficient("(w>0) * 0.5", args={'w':0})
    R = bloch_redfield_tensor(
        H=H,
        a_ops=[(A_op, spectra)],
        c_ops=[qutip.destroy(N)],
        sec_cutoff=cutoff,
        fock_basis=fock_basis
    )
    R = R[0] if not fock_basis else R
    assert isinstance(R, qutip.QobjEvo)
    for t in [0, 0.5, 1.0, 1.5]:
        R_expected = bloch_redfield_tensor(
            H=H(t),
            a_ops=[(A_op(t), spectra)],
            c_ops=[qutip.destroy(N)],
            sec_cutoff=cutoff,
            fock_basis=fock_basis
        )
        R_expected = R_expected[0] if not fock_basis else R_expected
        np.testing.assert_allclose(R(t).full(), R_expected.full(),
                                   rtol=1e-14, atol=1e-14)


def test_bloch_redfield_tensor_spectral_string():
    N = 5
    H = qutip.num(N)
    a = qutip.destroy(N)
    A_op = a + a.dag()
    spectra = "(w>0) * 0.5"
    R_eigs, evecs = bloch_redfield_tensor(
        H=H,
        a_ops=[(A_op, spectra)],
        c_ops=[a**2],
        fock_basis=False
    )
    assert isinstance(R_eigs, qutip.Qobj)
    assert isinstance(evecs, qutip.Qobj)

def test_bloch_redfield_tensor_spectral_callable():
    N = 5
    H = qutip.num(N)
    a = qutip.destroy(N)
    A_op = a + a.dag()
    spectra = lambda w: (w>0) * 0.5
    R_eigs, evecs = bloch_redfield_tensor(
        H=H,
        a_ops=[(A_op, spectra)],
        c_ops=[a**2],
        fock_basis=False
    )
    assert isinstance(R_eigs, qutip.Qobj)
    assert isinstance(evecs, qutip.Qobj)


def test_brcrossterm_time_dependent_b_op_and_arguments():
    H = 0.5 * qutip.sigmaz() + 0.2 * qutip.sigmax()
    a_op = qutip.destroy(2)
    b_op = qutip.QobjEvo([a_op.dag(), lambda t: np.cos(t) + 2.0])
    spec = qutip.coefficient(
        lambda t, w=0, g=1.0: g * (w >= 0), args={'w': 0, 'g': 1.0}
    )

    R_fock = brcrossterm(H, a_op, b_op, spec, fock_basis=True)
    assert isinstance(R_fock, qutip.QobjEvo)

    state = qutip.operator_to_vector(
        qutip.ket2dm((qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit())
    )
    for t in [0.0, 0.7]:
        R_static = brcrossterm(H, a_op, b_op(t), spec, fock_basis=True)
        np.testing.assert_allclose(
            (R_fock(t) @ state).full(),
            (R_static @ state).full(),
            rtol=1e-13,
            atol=1e-13,
        )

    H_td = qutip.QobjEvo([H, '1'])
    R_eig, _ = brcrossterm(
        H_td, a_op, a_op.dag(), spec,
        fock_basis=False, br_computation_method='dense'
    )
    R_eig.arguments({'g': 2.0})

    R_ref, _ = brcrossterm(
        H_td, a_op, a_op.dag(),
        qutip.coefficient(
            lambda t, w=0, g=2.0: g * (w >= 0), args={'w': 0, 'g': 2.0}
        ),
        fock_basis=False, br_computation_method='dense'
    )
    np.testing.assert_allclose(
        R_eig(0.3).full(), R_ref(0.3).full(), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        R_eig.matmul_data(0.3, state.data).to_array(),
        (R_ref(0.3) @ state).full(),
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize('fermionic', [False, True])
def test_bloch_redfield_tensor_complex_hamiltonian_basis(fermionic):
    H = 0.7 * qutip.sigmax() + 0.5 * qutip.sigmay() + 0.4 * qutip.sigmaz()
    c_ops = [0.2 * qutip.sigmam()]
    if fermionic:
        env = qutip.LorentzianEnvironment(T=0.5, mu=0.1, gamma=0.05, W=5.0)
        a_ops = [(qutip.destroy(2), env)]
    else:
        a_ops = [(qutip.sigmax(), lambda w: 0.2 if w >= 0 else 0.05)]

    R_fock = bloch_redfield_tensor(H, a_ops, c_ops=c_ops, fock_basis=True)
    R_eigs, evecs = bloch_redfield_tensor(
        H, a_ops, c_ops=c_ops, fock_basis=False
    )

    state = qutip.operator_to_vector(
        qutip.ket2dm((qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit())
    )
    fock_computed = R_fock @ state
    eig_computed = qutip.sprepost(evecs, evecs.dag()) @ (
        R_eigs @ qutip.sprepost(evecs.dag(), evecs) @ state
    )
    np.testing.assert_allclose(
        fock_computed.full(), eig_computed.full(), rtol=1e-13, atol=1e-13
    )


def test_bloch_redfield_tensor_eigenbasis_stays_sparse():
    """
    Verify bloch_redfield_tensor(..., fock_basis=False) preserves CSR sparsity
    when br_computation_method='sparse' and c_ops is empty, and matches
    fock_basis=True under exact basis transformation.
    """
    N = 10
    a = qutip.destroy(N)
    H = a.dag() * a + 0.2 * (a + a.dag()) + 0.05j * (a - a.dag())
    a_ops = [
        (a + a.dag(), lambda w: 0.1 * (w > 0)),
        (1j * (a - a.dag()), lambda w: 0.05 * (w > 0)),
    ]
    R_eig, evecs = bloch_redfield_tensor(
        H, a_ops, sec_cutoff=0.1, fock_basis=False,
        br_computation_method="sparse",
    )
    assert isinstance(R_eig.data, qutip.core.data.CSR)

    R_fock = bloch_redfield_tensor(
        H, a_ops, sec_cutoff=0.1, fock_basis=True,
        br_computation_method="sparse",
    )
    S = qutip.sprepost(evecs, evecs.dag())
    R_reconstructed = S @ R_eig @ S.dag()
    np.testing.assert_allclose(
        R_fock.full(), R_reconstructed.full(), rtol=1e-13, atol=1e-13
    )
