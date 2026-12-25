"""
Created on Wed May 29 11:23:46 2013

@author: dcriger
"""

import numpy as np
import pytest

from qutip import (
    Qobj, basis, identity, sigmax, sigmay, sigmaz, qeye, create, rand_super,
    rand_super_bcsz, rand_dm, tensor, super_tensor, kraus_to_choi,
    kraus_to_super, to_super, to_superpauli, superpauli_to_super, to_choi,
    to_kraus, to_chi, to_stinespring, operator_to_vector, vector_to_operator,
    sprepost, CoreOptions
)
from qutip.core.dimensions import Space
from qutip.core.energy_restricted import EnrSpace
from qutip.core.gates import swap


tol = 1e-8


def assert_kraus_equivalence(a, b, tol=tol):
    assert a.shape == b.shape
    assert a.dims == b.dims
    assert a.type == b.type
    # Kraus operators may vary by a global phase.  Let's find the first
    # non-zero element, set the phase such that that element has the same phase
    # in both, and then compare.  We have to take care to find the first
    # element.
    a, b = a.full(), b.full()
    a_nz = np.nonzero(np.abs(a) > tol)
    if len(a_nz[0]) == 0:
        np.testing.assert_allclose(b, 0, atol=tol)
    a_el, b_el = a[a_nz[0][0], a_nz[1][0]], b[a_nz[0][0], a_nz[1][0]]
    assert b_el != 0
    b *= (a_el / np.abs(a_el)) / (b_el / np.abs(b_el))
    np.testing.assert_allclose(a, b)


@pytest.fixture(scope="function",
                params=[2, 3, 7, pytest.param(EnrSpace([3, 3], 2), id="enr")])
def dimension(request):
    # There are also some cases in the file where this fixture is explicitly
    # overridden by a more local mark.  That is deliberate.
    return request.param


@pytest.fixture(scope="function", params=[
    pytest.param(rand_super, id="super"),
    pytest.param(rand_super_bcsz, id="super_bcz")
])
def superoperator(request, dimension):
    return request.param(dimension)


class TestSuperopReps:
    """
    A test class for the QuTiP function for applying superoperators to
    subsystems.
    """

    def test_ToSuperPauli(self):
        """
        Superoperator: Check that the Pauli Transfer Matrix of an Identity
        channel is an Identity matrix.
        """
        id_gate = to_super(qeye(2))

        ptm = to_superpauli(id_gate)

        expected_ptm = np.eye(4)

        assert np.allclose(ptm.full(), expected_ptm, atol=1e-12)

    def test_SuperPauliRoundTrip(self, random_generator):
        """
        Superoperator: Check that converting to Pauli basis and back
        is an identity: superpauli_to_super(to_superpauli(S)) == S.
        """
        superop = rand_super(2, seed=random_generator)

        pauli_rep = to_superpauli(superop)
        back_to_super = superpauli_to_super(pauli_rep)

        assert (back_to_super - superop).norm() < 1e-12

    def test_SuperPauliInvalidArgs(self, random_generator):
        """
        Superoperator: Ensure to_superpauli and superpauli_to_super
        raises ValueError for invalid arguments
        """
        qutrit_super = rand_super(3, seed=random_generator)
        invalid_type = np.eye(4)
        wrong_superrep = Qobj(np.eye(9))
        non_square = to_super(Qobj(np.ones((3, 4))))
        non_square.superrep = 'pauli'
        invalid_dims = to_super(Qobj(np.eye(9)))
        invalid_dims.superrep = 'pauli'

        with pytest.raises(ValueError, match="only defined for qubits."):
            to_superpauli(qutrit_super)
        with pytest.raises(TypeError, match="must be a Qobj."):
            superpauli_to_super(invalid_type)
        with pytest.raises(ValueError, match="superrep='pauli'"):
            superpauli_to_super(wrong_superrep)
        with pytest.raises(ValueError, match="only defined for qubit"):
            superpauli_to_super(invalid_dims)
        with pytest.raises(ValueError, match="must be a square."):
            superpauli_to_super(non_square)

    def test_non_square_map_raises_ValueError(self):
        """
        Superoperator: Ensure to_chi and to_superpauli raise a clear
        ValueError for maps whose input and output dimensions differ, e.g.
        the partial trace over the second qubit of a two-qubit system.
        """
        bra0, bra1 = basis(2, 0).dag(), basis(2, 1).dag()
        partial_trace = kraus_to_super(
            [tensor(qeye(2), bra0), tensor(qeye(2), bra1)]
        )
        # isometric embedding of one qubit into two qubits
        embedding = tensor(qeye(2), basis(2, 0))
        # same total size on both sides, but different tensor structure
        reshape = Qobj(np.eye(4), dims=[[2, 2], [4]])

        for channel in [partial_trace, embedding, reshape]:
            with pytest.raises(ValueError, match="same dimension"):
                to_chi(channel)
            with pytest.raises(ValueError, match="same dimension"):
                to_chi(to_choi(channel))
            with pytest.raises(ValueError, match="same dimension"):
                to_superpauli(channel)

    def test_to_choi_to_chi_unsupported_type_raises_TypeError(self):
        """
        Superoperator: Ensure to_choi and to_chi raise TypeError (not
        AttributeError) for a Qobj whose type is neither 'super' nor 'oper'.
        """
        unsupported = basis(2, 0)

        with pytest.raises(TypeError, match="not supported"):
            to_choi(unsupported)
        with pytest.raises(TypeError, match="not supported"):
            to_chi(unsupported)

    def test_SuperChoiSuper(self, superoperator):
        """
        Superoperator: Converting superoperator to Choi matrix and back.
        """
        choi_matrix = to_choi(superoperator)
        test_supe = to_super(choi_matrix)

        # Assert both that the result is close to expected, and has the right
        # type.
        assert (test_supe - superoperator).norm() < tol
        assert choi_matrix.type == "super" and choi_matrix.superrep == "choi"
        assert test_supe.type == "super" and test_supe.superrep == "super"

    @pytest.mark.parametrize('dimension', [2, 4])
    def test_SuperChoiChiSuper(self, dimension, random_generator):
        """
        Superoperator: Converting two-qubit superoperator through
        Choi and chi representations goes back to right superoperator.
        """
        superoperator = super_tensor(
            rand_super(dimension, seed=random_generator),
            rand_super(dimension, seed=random_generator),
        )

        choi_matrix = to_choi(superoperator)
        chi_matrix = to_chi(choi_matrix)
        test_supe = to_super(chi_matrix)

        # Assert both that the result is close to expected, and has the right
        # type.
        assert (test_supe - superoperator).norm() < tol
        assert choi_matrix.type == "super" and choi_matrix.superrep == "choi"
        assert chi_matrix.type == "super" and chi_matrix.superrep == "chi"
        assert test_supe.type == "super" and test_supe.superrep == "super"

    def test_ChoiKrausChoi(self, superoperator):
        """
        Superoperator: Convert superoperator to Choi matrix and back.
        """
        choi_matrix = to_choi(superoperator)
        kraus_ops = to_kraus(choi_matrix)
        test_choi = kraus_to_choi(kraus_ops)

        # Assert both that the result is close to expected, and has the right
        # type.
        assert (test_choi - choi_matrix).norm() < tol
        assert choi_matrix.type == "super" and choi_matrix.superrep == "choi"
        assert test_choi.type == "super" and test_choi.superrep == "choi"

    @pytest.mark.parametrize('sparse', [True, False])
    def test_KrausSuperKraus(self, superoperator, sparse):
        """
        Superoperator: Convert superoperator to Kraus and back.
        """
        kraus_ops = to_kraus(superoperator)
        test_super = kraus_to_super(kraus_ops, sparse=sparse)

        # Assert both that the result is close to expected, and has the right
        # type.
        assert (test_super - superoperator).norm() < tol
        assert test_super.type == "super" and test_super.superrep == "super"

    def test_NonSquareKrausSuperChoi(self):
        """
        Superoperator: Convert non-square Kraus operator to Super + Choi matrix
        and back.
        """
        zero = np.array([[1], [0]], dtype=complex)
        one = np.array([[0], [1]], dtype=complex)
        zero_log = np.kron(np.kron(zero, zero), zero)
        one_log = np.kron(np.kron(one, one), one)
        # non-square Kraus operator (isometry)
        kraus = Qobj(zero_log @ zero.T + one_log @ one.T)
        super = sprepost(kraus, kraus.dag())
        choi = to_choi(super)
        op1 = to_kraus(super)
        op2 = to_kraus(choi)
        op3 = to_super(choi)
        assert choi.type == "super" and choi.superrep == "choi"
        assert super.type == "super" and super.superrep == "super"
        assert_kraus_equivalence(op1[0], kraus, tol=1e-8)
        assert_kraus_equivalence(op2[0], kraus, tol=1e-8)
        assert abs((op3 - super).norm()) < 1e-8

    @pytest.mark.parametrize('sparse', [True, False])
    @pytest.mark.parametrize('kraus', [
        pytest.param(
            [Qobj(np.array([[1, 0], [0, 1], [0, 0]]), dims=[[3], [2]])],
            id="qubit_to_qutrit_isometry",
        ),
        pytest.param(
            [tensor(basis(2, i).dag(), qeye(2)) for i in range(2)],
            id="partial_trace",
        ),
    ])
    def test_NonSquareKrausToChoiAndSuper(self, kraus, sparse):
        """
        Superoperator: kraus_to_choi and kraus_to_super keep the input and
        output dimensions of non-square Kraus operators.
        """
        expected_super = sum(sprepost(k, k.dag()) for k in kraus)
        expected_choi = to_choi(expected_super)

        choi = kraus_to_choi(kraus)
        assert choi.dims == expected_choi.dims
        assert (choi - expected_choi).norm() < tol
        assert choi.iscptp

        test_super = kraus_to_super(kraus, sparse=sparse)
        assert test_super.dims == expected_super.dims
        assert (test_super - expected_super).norm() < tol
        assert test_super.iscptp

    def test_NeglectSmallKraus(self):
        """
        Superoperator: Convert Kraus to Choi matrix and back. Neglect tiny
        Kraus operators.
        """
        zero = np.array([[1], [0]], dtype=complex)
        one = np.array([[0], [1]], dtype=complex)
        zero_log = np.kron(np.kron(zero, zero), zero)
        one_log = np.kron(np.kron(one, one), one)
        # non-square Kraus operator (isometry)
        kraus = Qobj(zero_log @ zero.T + one_log @ one.T)
        super = sprepost(kraus, kraus.dag())
        # 1 non-zero Kraus operator the rest are zero
        sixteen_kraus_ops = to_kraus(super, tol=0.0)
        # default is tol=1e-9
        one_kraus_op = to_kraus(super)
        assert len(sixteen_kraus_ops) == 16
        assert len(one_kraus_op) == 1
        assert_kraus_equivalence(one_kraus_op[0], kraus, tol=tol)

    @staticmethod
    def _dephasing_plus_transpose(weight):
        """
        Dephasing channel plus ``weight`` times the transpose map. The lowest
        eigenvalue of its Choi matrix is ``-weight``.
        """
        dephasing = kraus_to_super([
            np.sqrt(0.9) * qeye(2), np.sqrt(0.1) * sigmaz()
        ])
        transpose = Qobj(np.eye(4)[[0, 2, 1, 3]], dims=dephasing.dims,
                         superrep='super')
        return dephasing + weight * transpose

    @pytest.mark.parametrize('weight', [1, 1e-3, 2e-7])
    def test_to_kraus_not_completely_positive(self, weight):
        """
        Superoperator: to_kraus raises if the map has no Kraus decomposition.
        """
        channel = self._dephasing_plus_transpose(weight)
        with pytest.raises(ValueError, match="not completely positive"):
            to_kraus(channel)
        with pytest.raises(ValueError, match="not completely positive"):
            to_kraus(to_choi(channel))

    @pytest.mark.parametrize(['weight', 'tol'], [
        (5e-8, 1e-9), (1e-8, 1e-9), (1e-8, 0.0), (1e-4, 1e-3),
    ])
    def test_to_kraus_negative_noise(self, weight, tol):
        """
        Superoperator: to_kraus treats tiny negative eigenvalues as zero.
        """
        channel = self._dephasing_plus_transpose(weight)
        kraus_ops = to_kraus(channel, tol=tol)
        assert all(np.isfinite(op.full()).all() for op in kraus_ops)
        np.testing.assert_allclose(
            kraus_to_super(kraus_ops).full(), channel.full(), atol=2 * weight
        )

    @pytest.mark.parametrize('scale', [1e-3, 1e3])
    def test_to_kraus_negative_limit_scales(self, scale):
        """
        Superoperator: the limit for negative eigenvalues in to_kraus is
        relative to the largest eigenvalue.
        """
        noisy = scale * self._dephasing_plus_transpose(5e-8)
        assert all(np.isfinite(op.full()).all() for op in to_kraus(noisy))
        with pytest.raises(ValueError, match="not completely positive"):
            to_kraus(scale * self._dephasing_plus_transpose(1e-5))

    def test_SuperPreservesSelf(self, superoperator):
        """
        Superoperator: to_super(q) returns q if q is already a
        supermatrix.
        """

        assert superoperator is to_super(superoperator)

    def test_ChoiPreservesSelf(self, superoperator):
        """
        Superoperator: to_choi(q) returns q if q is already Choi.
        """
        choi = to_choi(superoperator)
        assert choi is to_choi(choi)

    def test_random_iscptp(self, superoperator):
        """
        Superoperator: Randomly generated superoperators are
        correctly reported as CPTP and HP.
        """
        with CoreOptions(atol=1e-9):
            assert superoperator.iscptp
            assert superoperator.ishp


    # Conjugation by a creation operator
    a = create(2).dag()
    S = sprepost(a, a.dag())

    # A single off-diagonal element
    S_ = sprepost(a, a)

    # Check that a linear combination of bipartite unitaries is CPTP and HP.
    S_U = (
        to_super(tensor(sigmax(), identity(2))) +
        to_super(tensor(identity(2), sigmay()))
    ) / 2

    # The partial transpose map, whose Choi matrix is SWAP
    ptr_swap = Qobj(swap(), dims=[[[2], [2]]]*2, superrep='choi')

    # Subnormalized maps (representing erasure channels, for instance)
    subnorm_map = Qobj(identity(4) * 0.9, dims=[[[2], [2]]]*2,
                       superrep='super')

    @pytest.mark.parametrize(['qobj',  'shouldhp', 'shouldcp', 'shouldtp'], [
        pytest.param(S, True, True, False, id="conjugatio by create op"),
        pytest.param(S_, False, False, False, id="single off-diag"),
        pytest.param(identity(2), True, True, True, id="Identity"),
        pytest.param(sigmax(), True, True, True, id="Pauli X"),
        pytest.param(
            tensor(sigmax(), identity(2)), True, True, True,
            id="bipartite system",
        ),
        pytest.param(
            S_U, True, True, True, id="linear combination of bip. unitaries",
        ),
        pytest.param(ptr_swap,  True, False, True, id="partial transpose map"),
        pytest.param(subnorm_map, True, True, False, id="subnorm map"),
        pytest.param(basis(2), False, False, False, id="not an operator"),
    ])
    def test_known_iscptp(self, qobj, shouldhp, shouldcp, shouldtp):
        """
        Superoperator: ishp, iscp, istp and iscptp known cases.
        """
        assert qobj.ishp == shouldhp
        assert qobj.iscp == shouldcp
        assert qobj.istp == shouldtp
        assert qobj.iscptp == (shouldcp and shouldtp)

    def test_choi_tr(self, dimension):
        """
        Superoperator: Trace returned by to_choi matches docstring.
        """
        if isinstance(dimension, Space):
            N = dimension.size
        else:
            N = dimension
        assert abs(to_choi(identity(dimension)).tr() - N) <= tol

    def test_stinespring_cp(self, dimension, random_generator):
        """
        Stinespring: A and B match for CP maps.
        """
        superop = rand_super_bcsz(dimension, seed=random_generator)
        A, B = to_stinespring(superop)

        assert (A - B).norm() < tol

    @pytest.mark.repeat(3)
    @pytest.mark.parametrize('dimension', [2, 3, 7])
    def test_stinespring_agrees(self, dimension, random_generator):
        """
        Stinespring: Partial Tr over pair agrees w/ supermatrix.
        """
        map = rand_super_bcsz(dimension, seed=random_generator)
        state = rand_dm(dimension, seed=random_generator)

        S = to_super(map)
        A, B = to_stinespring(map)

        q1 = vector_to_operator(
            S * operator_to_vector(state)
        )
        # FIXME: problem if Kraus index is implicitly
        #        ptraced!
        q2 = (A * state * B.dag()).ptrace((0,))

        assert (q1 - q2).norm('tr') <= tol

    @pytest.mark.parametrize('dimension', [2, 3, 7])
    def test_stinespring_dims(self, dimension):
        """
        Stinespring: Check that dims of channels are preserved.
        """
        chan = super_tensor(to_super(sigmax()), to_super(qeye(dimension)))
        A, B = to_stinespring(chan)
        assert A.dims == [[2, dimension, 1], [2, dimension]]
        assert B.dims == [[2, dimension, 1], [2, dimension]]

    @pytest.mark.parametrize('kraus', [
        pytest.param(
            [Qobj(np.array([[1, 0], [0, 1], [0, 0]]), dims=[[3], [2]])],
            id="qubit_to_qutrit_isometry",
        ),
        pytest.param(
            [tensor(basis(2, i).dag(), qeye(2)) for i in range(2)],
            id="partial_trace",
        ),
    ])
    def test_stinespring_non_square(self, kraus):
        """
        Stinespring: channels whose input and output dimensions differ.
        """
        chan = sum(to_super(k) for k in kraus)
        out_dims, in_dims = chan.dims[0][0], chan.dims[1][0]
        A, B = to_stinespring(chan)

        assert A.dims == [out_dims + [len(kraus)], in_dims]
        assert B.dims == [out_dims + [len(kraus)], in_dims]
        assert (A - B).norm() < tol

        state = rand_dm(in_dims, seed=1)
        expected = chan(state)
        result = (A * state * B.dag()).ptrace(list(range(len(out_dims))))
        assert (result - expected).norm('tr') <= tol

    @pytest.mark.parametrize('dimension', [2, 4, 8])
    def test_chi_choi_roundtrip(self, dimension, random_generator):

        superop = rand_super_bcsz(dimension, seed=random_generator)
        superop = to_chi(superop)
        rt_superop = to_chi(to_choi(superop))
        dif = (rt_superop - superop).norm()

        assert dif == pytest.approx(0, abs=1e-7)
        assert rt_superop.type == superop.type
        assert rt_superop.dims == superop.dims

    chi_sigmax = [
        [0, 0, 0, 0],
        [0, 4, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ]
    chi_diag2 = [
        [4, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ]
    rotX_pi_4 = (-1j * sigmax() * np.pi / 4).expm()
    chi_rotX_pi_4 = [
        [2, 2j, 0, 0],
        [-2j, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ]

    @pytest.mark.parametrize(['superop', 'chi_expected'], [
        pytest.param(sigmax(), chi_sigmax),
        pytest.param(to_super(sigmax()), chi_sigmax),
        pytest.param(qeye(2), chi_diag2),
        pytest.param(rotX_pi_4, chi_rotX_pi_4)
    ])
    def test_chi_known(self, superop, chi_expected):
        """
        Superoperator: Chi-matrix for known cases is correct.
        """
        chi_actual = to_chi(superop)
        chiq = Qobj(
            chi_expected, dims=[[[2], [2]], [[2], [2]]], superrep='chi',
        )
        assert (chi_actual - chiq).norm() < tol
