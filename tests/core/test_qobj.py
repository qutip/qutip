import numbers
import operator
import pytest

import numpy as np
import scipy.sparse
import scipy.linalg

import qutip
from qutip.core import data as _data
from qutip.core.dimensions import flatten


@pytest.fixture(params=[_data.CSR, _data.Dense], ids=["CSR", "Dense"])
def datatype(request):
    return request.param


def _random_not_singular(N, random_generator):
    """
    return a N*N complex array with determinant not 0.
    """
    data = np.zeros((1, 1))
    while np.linalg.det(data) <= 1e-6:
        data = random_generator.random((N, N)) + \
               1j * random_generator.random((N, N)) - (0.5 + 0.5j)
    return data


def assert_hermicity(oper, hermicity):
    # Check the cached isherm, if any exists.
    assert oper.isherm == hermicity
    # Force a reset of the cached value for isherm.
    oper._isherm = None
    # Force a recalculation of isherm.
    assert oper.isherm == hermicity


def test_QobjData(random_generator):
    "qutip.Qobj data"
    N = 10
    data1 = _random_not_singular(N, random_generator)
    q1 = qutip.Qobj(data1)
    assert isinstance(q1.data, qutip.core.data.Data)
    assert np.all(q1.data.to_array() == data1)

    data2 = _random_not_singular(N, random_generator)
    data2 = scipy.sparse.csr_matrix(data2)
    q2 = qutip.Qobj(data2)
    assert isinstance(q2.data, qutip.core.data.Data)


@pytest.mark.parametrize("original_data",
    [
        lambda data: qutip.data.Dense(data),
        lambda data: qutip.data.csr.identity(2),
        lambda data: qutip.Qobj(data),
        lambda data: data,
    ],
    ids=["Dense", "CSR", "Qobj", "ndarray"]
)
@pytest.mark.parametrize("copy", [True, False],
                         ids=["copy=True", "copy=False"])
def test_QobjCopyArgument(original_data, copy, random_generator):
    """Tests that Qobj copy argument works properly when instantiating Qobj."""
    original_data = original_data(_random_not_singular(2, random_generator))
    with qutip.CoreOptions(default_dtype_scope="creation"):
        # default_dtype_scope="full" would break the copy logic
        qobj_data = qutip.Qobj(original_data, copy=copy).data

        if isinstance(original_data, qutip.Qobj):
            # Qobj copies the data of another Qobj, so we take `data` if
            # original_data was a Qobj
            original_data = original_data.data

        if isinstance(original_data, np.ndarray):
            # For numpy object we compare with data's data. This should be dense so
            # we get its data as ndarray.
            qobj_data = qobj_data.as_ndarray()

            # We look at the memory and see if it is shared or not to asses wether
            # copy argument worked or not.
            assert np.shares_memory(qobj_data, original_data) != copy

        else:
            assert (original_data is qobj_data) != copy


def test_QobjType(random_generator):
    "qutip.Qobj type"
    N = int(np.ceil(10.0 * random_generator.random())) + 5

    ket_data = random_generator.random((N, 1))
    ket_qobj = qutip.Qobj(ket_data)
    assert ket_qobj.type == 'ket'
    assert ket_qobj.isket

    bra_data = random_generator.random((1, N))
    bra_qobj = qutip.Qobj(bra_data)
    assert bra_qobj.type == 'bra'
    assert bra_qobj.isbra

    oper_data = random_generator.random((N, N))
    oper_qobj = qutip.Qobj(oper_data)
    assert oper_qobj.type == 'oper'
    assert oper_qobj.isoper

    N = 9
    super_data = random_generator.random((N, N))
    super_qobj = qutip.Qobj(super_data, dims=[[[3], [3]], [[3], [3]]])
    assert super_qobj.type == 'super'
    assert super_qobj.issuper
    assert super_qobj.superrep == 'super'

    super_data = random_generator.random(N)
    super_qobj = qutip.Qobj(super_data, dims=[[[3], [3]], [[1]]])
    assert super_qobj.type == 'operator-ket'
    assert super_qobj.isoperket
    assert super_qobj.superrep == 'super'

    super_data = random_generator.random((1, N))
    super_qobj = qutip.Qobj(super_data, dims=[[[1]], [[3], [3]]])
    assert super_qobj.type == 'operator-bra'
    assert super_qobj.isoperbra
    assert super_qobj.superrep == 'super'

    operket_qobj = qutip.operator_to_vector(oper_qobj)
    assert operket_qobj.isoperket
    assert operket_qobj.dag().isoperbra


class TestQobjHermicity:
    def test_standard(self, random_generator):
        base = _random_not_singular(10, random_generator)
        assert_hermicity(qutip.Qobj(base), False)
        assert_hermicity(qutip.Qobj(base + base.conj().T), True)
        assert_hermicity(qutip.destroy(5), False)
        assert_hermicity(qutip.create(5), False)

    def test_addition(self):
        q_a, q_ad = qutip.destroy(5), qutip.create(5)
        # test addition of two nonhermitian operators adding up to be hermitian
        q_x = q_a + q_ad
        assert_hermicity(q_x, True)
        # test addition of one hermitan and one nonhermitian operator
        assert_hermicity(q_x + q_a, False)
        # test addition of two hermitan operators
        assert_hermicity(q_x + q_x, True)

    def test_multiplication(self):
        # Test multiplication of two Hermitian operators.  This results in a
        # skew-Hermitian operator, so we're checking here that __mul__ doesn't
        # set wrong metadata.
        assert_hermicity(qutip.sigmax() * qutip.sigmay(), False)
        # Similarly, we need to check that -Z = X * iY is correctly identified
        # as Hermitian.
        assert_hermicity(1j * qutip.sigmax() * qutip.sigmay(), True)


def assert_unitarity(oper, unitarity):
    # Check the cached isunitary.
    assert oper.isunitary == unitarity

    # Force a reset of the cached value for isunitary.
    oper._isunitary = None
    # Force a recalculation of isunitary.
    assert oper.isunitary == unitarity


def test_QobjUnitaryOper():
    "qutip.Qobj unitarity"
    # Check some standard operators
    Sx = qutip.sigmax()
    Sy = qutip.sigmay()
    assert_unitarity(qutip.qeye(4), True)
    assert_unitarity(Sx, True)
    assert_unitarity(Sy, True)
    assert_unitarity(qutip.sigmam(), False)
    assert_unitarity(qutip.destroy(10), False)
    # Check multiplcation of unitary is unitary
    assert_unitarity(Sx*Sy, True)
    # Check some other operations clear unitarity
    assert_unitarity(Sx+Sy, False)
    assert_unitarity(4*Sx, False)
    assert_unitarity(Sx*4, False)
    assert_unitarity(4+Sx, False)
    assert_unitarity(Sx+4, False)
    # Check that when multipliying scalar numbers with absolute value 1 we
    # maintain unitarity.
    assert_unitarity(Sx*np.exp(5j), True)
    assert_unitarity(Sx*1j, True)
    assert_unitarity(Sx*1, True)
    # Chech that if qobj is _not_ unitary, operation by scalar set it to `None`
    # We do not know if it is unitary until we check the whole matrix again.
    assert (qutip.sigmam()*4)._isunitary == None  # Non unitary
    # This may be removed in the future as if scalar has abs value of 1 and
    # matrix is not unitary, output wont be unitary.
    assert (qutip.sigmam()*1)._isunitary == None


def assert_cptp_properties(qobj, ishp, iscp, istp, iscptp):
    """Check cached and recomputed values for the four CP/TP properties."""
    assert qobj.ishp == ishp
    assert qobj.iscp == iscp
    assert qobj.istp == istp
    assert qobj.iscptp == iscptp
    # Reset caches and verify recomputation gives the same results.
    qobj._ishp = None
    qobj._iscp = None
    qobj._istp = None
    qobj._iscptp = None
    assert qobj.ishp == ishp
    assert qobj.iscp == iscp
    assert qobj.istp == istp
    assert qobj.iscptp == iscptp


class TestQobjCPTPCaching:
    def test_identity_channel(self):
        # The identity channel sprepost(I, I) is a valid CPTP map.
        channel = qutip.sprepost(qutip.qeye(2), qutip.qeye(2))
        assert_cptp_properties(channel, ishp=True, iscp=True, istp=True, iscptp=True)

    def test_non_channel(self):
        # 2 * partial_transpose(bell_dm) as a Choi matrix is HP and TP but not
        # CP (it has a negative eigenvalue), so it is not a valid channel.
        rho = qutip.ket2dm(qutip.bell_state())
        rho_out = qutip.partial_transpose(rho, [0, 1])
        J = 2 * rho_out
        J.dims = [[[2], [2]], [[2], [2]]]
        J.superrep = 'choi'
        assert_cptp_properties(J, ishp=True, iscp=False, istp=True, iscptp=False)

    def test_non_super_returns_false(self):
        # For a plain ket, all four should be False.
        ket = qutip.basis(2, 0)
        assert_cptp_properties(ket, ishp=False, iscp=False, istp=False, iscptp=False)

    def test_cache_invalidated_by_dims_setter(self):
        # Build an oper, cache its properties, then promote it to a super via
        # dims + superrep. The cached values must be cleared.
        rho = qutip.ket2dm(qutip.bell_state())
        rho_out = qutip.partial_transpose(rho, [0, 1])
        J = 2 * rho_out
        # Access properties while still an oper to populate the cache.
        _ = J.isunitary
        _ = J.ishp
        _ = J.iscp
        _ = J.istp
        _ = J.iscptp
        assert J._ishp is not None
        # Now change dims and superrep — caches must be cleared.
        J.dims = [[[2], [2]], [[2], [2]]]
        assert J._ishp is None
        assert J._iscp is None
        assert J._istp is None
        assert J._iscptp is None
        assert J._isunitary is None

    def test_cache_invalidated_by_superrep_setter(self):
        channel = qutip.sprepost(qutip.qeye(2), qutip.qeye(2))
        _ = channel.ishp
        _ = channel.iscp
        _ = channel.istp
        _ = channel.iscptp
        assert channel._ishp is not None
        channel.superrep = 'choi'
        assert channel._ishp is None
        assert channel._iscp is None
        assert channel._istp is None
        assert channel._iscptp is None

    def test_cache_invalidated_by_data_setter(self):
        channel = qutip.sprepost(qutip.qeye(2), qutip.qeye(2))
        _ = channel.isherm
        _ = channel.isunitary
        _ = channel.ishp
        _ = channel.iscp
        _ = channel.istp
        _ = channel.iscptp
        assert channel._isherm is not None
        assert channel._ishp is not None
        # Replace data with a copy of itself — all caches must be cleared.
        channel.data = channel.data.copy()
        assert channel._isherm is None
        assert channel._isunitary is None
        assert channel._ishp is None
        assert channel._iscp is None
        assert channel._istp is None
        assert channel._iscptp is None

    def test_copy_preserves_cache(self):
        channel = qutip.sprepost(qutip.qeye(2), qutip.qeye(2))
        _ = channel.ishp
        _ = channel.iscp
        _ = channel.istp
        _ = channel.iscptp
        copied = channel.copy()
        assert copied._ishp == channel._ishp
        assert copied._iscp == channel._iscp
        assert copied._istp == channel._istp
        assert copied._iscptp == channel._iscptp


def test_QobjDimsShape(random_generator):
    "qutip.Qobj shape"
    N = 10
    data = _random_not_singular(N, random_generator)

    q1 = qutip.Qobj(data)
    assert q1.dims == [[10], [10]]
    assert q1.shape == (10, 10)

    data = (random_generator.random((N, 1))
            + 1j*random_generator.random((N, 1)) - (0.5+0.5j))

    q1 = qutip.Qobj(data)
    assert q1.dims == [[10], [1]]
    assert q1.shape == (10, 1)

    data = _random_not_singular(4, random_generator)

    q1 = qutip.Qobj(data, dims=[[2, 2], [2, 2]])
    assert q1.dims == [[2, 2], [2, 2]]
    assert q1.shape == (4, 4)


def test_QobjMulNonsquareDims():
    """
    qutip.Qobj: multiplication w/ non-square qobj.dims

    Checks for regression of #331.
    """
    data = np.array([[0, 1], [1, 0]])

    q1 = qutip.Qobj(data, dims=[[2, 1], [2]])
    q2 = qutip.Qobj(data, dims=[[2], [2]])

    assert (q1 * q2).dims == [[2, 1], [2]]
    assert (q2 * q1.dag()).dims == [[2], [2, 1]]
    assert (q1 * q2 * q1.dag()).dims == [[2, 1], [2, 1]]

    # Because of the above, we also need to check for extra indices
    # that aren't of length 1.
    q1 = qutip.Qobj([[1.+0.j,  0.+0.j],
                     [0.+0.j,  1.+0.j],
                     [0.+0.j,  1.+0.j],
                     [1.+0.j,  0.+0.j],
                     [0.+0.j,  0.-1.j],
                     [0.+1.j,  0.+0.j],
                     [1.+0.j,  0.+0.j],
                     [0.+0.j, -1.+0.j]],
                    dims=[[4, 2], [2]])
    assert (q1 * q2 * q1.dag()).dims == [[4, 2], [4, 2]]


def test_QobjAddition(random_generator):
    "qutip.Qobj addition"
    data1 = np.array([[1, 2], [3, 4]])
    data2 = np.array([[5, 6], [7, 8]])
    data3 = data1 + data2

    q1 = qutip.Qobj(data1)
    q2 = qutip.Qobj(data2)
    q3 = qutip.Qobj(data3)

    q4 = q1 + q2
    q4_isherm = q4.isherm
    q4._isherm = None  # clear cached values
    assert q4_isherm == q4.isherm

    # check elementwise addition/subtraction
    assert q3 == q4

    # check that addition is commutative
    assert q1 + q2 == q2 + q1

    data = random_generator.random((5, 5))
    q = qutip.Qobj(data)
    x1 = q + 5
    x2 = 5 + q
    data = data + np.eye(5) * 5
    assert np.all(x1.full() == data)
    assert np.all(x2.full() == data)


def test_QobjSubtraction(random_generator):
    "qutip.Qobj subtraction"
    data1 = _random_not_singular(5, random_generator)
    q1 = qutip.Qobj(data1)

    data2 = _random_not_singular(5, random_generator)
    q2 = qutip.Qobj(data2)

    q3 = q1 - q2
    data3 = data1 - data2
    assert np.all(q3.full() == data3)

    q4 = q2 - q1
    data4 = data2 - data1
    assert np.all(q4.full() == data4)


def test_QobjMultiplication():
    "qutip.Qobj multiplication"
    data1 = np.array([[1, 2], [3, 4]])
    data2 = np.array([[5, 6], [7, 8]])

    data3 = np.dot(data1, data2)

    q1 = qutip.Qobj(data1)
    q2 = qutip.Qobj(data2)
    q3 = qutip.Qobj(data3)

    q4 = q1 * q2

    assert q3 == q4


# Allowed mul operations (scalar)
@pytest.mark.parametrize("scalar",
                         [2+2j,  np.array(2+2j)],
                         ids=[
                             "python_number",
                             "scalar_like_array_shape_0",
                         ])
def test_QobjMulValidScalar(scalar):
    "Tests multiplication of Qobj times scalar."
    data = np.array([[1, 2], [3, 4]])
    q = qutip.Qobj(data)
    expect = data * (2+2j)

    # Check __mul__
    result = q * scalar
    assert np.all(result.full() == expect)

    # Check __rmul__
    result = scalar * q
    assert np.all(result.full() == expect)


# We do not allow yet qobj being multiplied by a numpy array that does not
# represent a scalar. If we include the feature of numpy broadcasting an qobj
# as scalar, this test should be removed.
@pytest.mark.parametrize("not_scalar",
                         [np.array([2j, 1]), np.array([[1, 2], [3, 4]])],
                         ids=[
                             "not_scalar_like_vector",
                             "not_scalar_like_matrix",
                         ])
def test_QobjMulNotValidScalar(not_scalar):
    q1 = qutip.Qobj(np.array([[1, 2], [3, 4]]))

    with pytest.raises(TypeError):
        not_scalar * q1

    with pytest.raises(TypeError):
        q1 * not_scalar


# Allowed division operations (scalar)
@pytest.mark.parametrize("scalar",
                         [2+2j,  np.array(2+2j)],
                         ids=[
                             "python_number",
                             "scalar_like_array_shape_0",
                         ])
def test_QobjDivisionValidScalar(scalar):
    "Tests multiplication of Qobj times scalar."
    data = np.array([[1, 2], [3, 4]])
    q = qutip.Qobj(data)
    expect = data / (2+2j)

    # Check __truediv__
    result = q / scalar
    assert np.all(result.full() == expect)


# Similar as in test_QobjMulNotValidScalar, we do not allow multiplication by
# non scalar numpy values. This should also be removed in case of implementing
# broadcasting rules for Qobj.
@pytest.mark.parametrize("not_scalar",
                         [np.array([2j, 1]), np.array([[1, 2], [3, 4]])],
                         ids=[
                             "not_scalar_like_vector",
                             "not_scalar_like_matrix",
                         ])
def test_QobjDivisionNotValidScalar(not_scalar):
    q1 = qutip.Qobj(np.array([[1, 2], [3, 4]]))

    with pytest.raises(TypeError):
        q1 / not_scalar


def test_QobjNotImplemented():
    class MockerScalar():
        def __mul__(self, other):
            return "object not accepted by _data.mul, mul"

        def __rmul__(self, other):
            return "object not accepted by _data.mul, rmul"

        def __rtruediv__(self, other):
            return "object not accepted by _data.mul, rtruediv"

    qobj = qutip.Qobj(np.array([[1, 2], [3, 4]]))
    scalar = MockerScalar()
    assert (qobj*scalar) == "object not accepted by _data.mul, rmul"
    assert (scalar*qobj) == "object not accepted by _data.mul, mul"
    assert (qobj/scalar) == "object not accepted by _data.mul, rtruediv"


def test_QobjDivision(random_generator):
    "qutip.Qobj division"
    data = _random_not_singular(5, random_generator)
    q = qutip.Qobj(data)
    randN = 10 * random_generator.random()
    q = q / randN
    assert np.allclose(q.full(), data/randN)


def test_QobjPower(random_generator):
    "qutip.Qobj power"
    data = _random_not_singular(5, random_generator)
    q = qutip.Qobj(data)
    np.testing.assert_allclose((q**2).full(), data @ data, atol=1e-12)
    np.testing.assert_allclose((q**3).full(), data @ data @ data, atol=1e-12)


def test_QobjNeg(random_generator):
    "qutip.Qobj negation"
    data = _random_not_singular(5, random_generator)
    q = qutip.Qobj(data)
    x = -q
    assert np.all(x.full() == -data)
    assert q.isherm == x.isherm
    assert q.type == x.type


def test_QobjEquals(random_generator):
    "qutip.Qobj equals"
    data = _random_not_singular(5, random_generator)
    q1 = qutip.Qobj(data)
    q2 = qutip.Qobj(data)
    assert q1 == q2

    q1 = qutip.Qobj(data)
    q2 = qutip.Qobj(-data)
    assert q1 != q2

    # data's entry are of order 1,
    with qutip.CoreOptions(atol=10):
        assert q1 == q2
        assert q1 != q2 * 100

    with qutip.CoreOptions(rtol=10):
        assert q1 == q2
        assert q1 == q2 * 100


def test_QobjGetItem(random_generator):
    "qutip.Qobj getitem"
    data = _random_not_singular(5, random_generator)
    q = qutip.Qobj(data)
    assert q[0, 0] == data[0, 0]
    assert q[-1, 2] == data[-1, 2]


def test_CheckMulType(random_generator):
    "qutip.Qobj multiplication type"
    # ket-bra and bra-ket multiplication
    psi = qutip.basis(5, 0)
    dm = psi * psi.dag()
    assert dm.isoper
    assert dm.isherm

    nrm = psi.dag() * psi
    assert isinstance(nrm, numbers.Complex)
    assert abs(nrm) == 1

    # operator-operator multiplication
    H1 = qutip.rand_herm(3, seed=random_generator)
    H2 = qutip.rand_herm(3, seed=random_generator)
    out = H1 * H2
    assert out.isoper
    out = H1 * H1
    assert out.isoper
    assert out.isherm
    out = H2 * H2
    assert out.isoper
    assert out.isherm

    U = qutip.rand_unitary(5, seed=random_generator)
    out = U.dag() * U
    assert out.isoper
    assert out.isherm

    N = qutip.num(5)

    out = N * N
    assert out.isoper
    assert out.isherm

    # operator-ket and bra-operator multiplication
    op = qutip.sigmax()
    ket1 = qutip.basis(2, 0)
    ket2 = op * ket1
    assert ket2.isket

    bra1 = qutip.basis(2, 0).dag()
    bra2 = bra1 * op
    assert bra2.isbra

    assert bra2.dag() == ket2

    # superoperator-operket and operbra-superoperator multiplication
    sop = qutip.to_super(qutip.sigmax())
    opket1 = qutip.operator_to_vector(qutip.fock_dm(2, 0))
    opket2 = sop * opket1
    assert opket2.isoperket

    opbra1 = qutip.operator_to_vector(qutip.fock_dm(2, 0)).dag()
    opbra2 = opbra1 * sop
    assert opbra2.isoperbra

    assert opbra2.dag() == opket2


def test_operator_ket_superrep():
    sop = qutip.to_super(qutip.sigmax())
    opket1 = qutip.operator_to_vector(qutip.fock_dm(2, 0))
    opket2 = sop * opket1
    assert opket1.superrep == opket2.superrep

    opbra1 = qutip.operator_to_vector(qutip.fock_dm(2, 0)).dag()
    opbra2 = opbra1 * sop
    assert opbra1.superrep == opbra2.superrep


def test_QobjConjugate(random_generator):
    "qutip.Qobj conjugate"
    data = _random_not_singular(5, random_generator)
    A = qutip.Qobj(data)
    B = A.conj()
    assert np.all(B.full() == data.conj())
    assert A.isherm == B.isherm
    assert A.type == B.type
    assert A.superrep == B.superrep


def test_QobjDagger(random_generator):
    "qutip.Qobj adjoint (dagger)"
    data = _random_not_singular(5, random_generator)
    A = qutip.Qobj(data)
    B = A.dag()
    assert np.all(B.full() == data.conj().T)
    assert A.isherm == B.isherm
    assert A.type == B.type
    assert A.superrep == B.superrep


def test_QobjDiagonals(random_generator):
    "qutip.Qobj diagonals"
    data = _random_not_singular(5, random_generator)
    A = qutip.Qobj(data)
    b = A.diag()
    assert np.all(b == np.diag(data))


def test_diag_type():
    assert qutip.sigmaz().diag().dtype == np.float64
    assert (1j * qutip.sigmaz()).diag().dtype == np.complex128
    with qutip.CoreOptions(auto_real_casting=False):
        assert qutip.sigmaz().diag().dtype == np.complex128


def test_QobjEigenEnergies():
    "qutip.Qobj eigenenergies"
    data = np.eye(5)
    A = qutip.Qobj(data)
    b = A.eigenenergies()
    assert np.all(b == np.ones(5))

    data = np.diag(np.arange(10))
    A = qutip.Qobj(data)
    b = A.eigenenergies()
    assert np.all(b == np.arange(10))

    data = np.diag(np.arange(10))
    A = 5 * qutip.Qobj(data)
    b = A.eigenenergies()
    assert np.all(b == 5*np.arange(10))


@pytest.mark.parametrize("space", [
    qutip.core.dimensions.Space(5),
    qutip.core.dimensions.Space([2, 3]),
    qutip.energy_restricted.EnrSpace([2, 3], 2),
])
def test_QobjEigenStates(space):
    "qutip.Qobj eigenstates"
    N = space.size
    data = np.eye(N)
    A = qutip.Qobj(data, dims=[space, space])
    b, c = A.eigenstates()
    assert np.all(b == np.ones(N))
    kets = [qutip.basis(space, space.idx2dims(k)) for k in range(N)]
    for k in range(N):
        assert c[k]._dims[0] == space
        assert c[k] == kets[k]


def test_QobjEigenStatesOutputType(random_generator):
    op = qutip.rand_herm(5, seed=random_generator)

    _, kets = op.eigenstates(output_type='kets', phase_fix=0)
    _, oper = op.eigenstates(output_type='oper', phase_fix=0)

    assert qutip.Qobj(
           np.hstack([vec.full() for vec in kets]), dims=[5, 5]) == oper


def test_QobjEigenStatesBadOutputType():
    with pytest.raises(ValueError, match="output_type"):
        qutip.sigmaz().eigenstates(output_type='ket')


def test_QobjExpm(random_generator):
    "qutip.Qobj expm (dense)"
    data = _random_not_singular(15, random_generator)
    A = qutip.Qobj(data)
    B = A.expm()
    np.testing.assert_allclose(B.full(), scipy.linalg.expm(data), atol=1e-10)


def test_QobjExpmExplicitlySparse(random_generator):
    "qutip.Qobj expm (sparse)"
    data = _random_not_singular(15, random_generator)
    A = qutip.Qobj(data)
    B = A.expm(dtype=qutip.data.CSR)
    np.testing.assert_allclose(B.full(), scipy.linalg.expm(data), atol=1e-10)


def test_QobjExpmZeroOper():
    "qutip.Qobj expm zero_oper (#493)"
    A = qutip.Qobj(np.zeros((5, 5), dtype=complex))
    B = A.expm()
    assert B == qutip.qeye(5)


def test_QobjLogm(random_generator):
    "qutip.Qobj expm (dense)"
    data = _random_not_singular(15, random_generator)
    A = qutip.Qobj(data)
    B = A.logm()
    np.testing.assert_allclose(B.full(), scipy.linalg.logm(data), atol=1e-10)


def test_QobjLogmExplicitlySparse(random_generator):
    "qutip.Qobj logm (sparse)"
    data = _random_not_singular(15, random_generator)
    A = qutip.Qobj(data).to("csr")
    B = A.logm()
    np.testing.assert_allclose(B.full(), scipy.linalg.logm(data), atol=1e-10)


def test_QobjLogmZeroOper():
    "qutip.Qobj logm zero_oper (#493)"
    A = qutip.qeye(5)
    B = A.logm()
    assert B == qutip.qzero(5)


def test_QobjLogmNonSquareError():
    "qutip.Qobj logm raises with a logm-specific message on non-square input"
    A = qutip.Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(TypeError, match="logm is only valid"):
        A.logm()


def test_Qobj_sqrtm(random_generator):
    "qutip.Qobj sqrtm"
    data = _random_not_singular(5, random_generator)
    A = qutip.Qobj(data)
    B = A.sqrtm()
    assert A == B * B


def test_Qobj_inv(random_generator):
    "qutip.Qobj inv"
    data = _random_not_singular(5, random_generator)
    A = qutip.Qobj(data)
    B = A.inv()
    assert qutip.qeye(5) == A * B
    assert qutip.qeye(5) == B * A
    B = A.inv(sparse=True)
    assert qutip.qeye(5) == A * B
    assert qutip.qeye(5) == B * A


def test_QobjFull(random_generator):
    "qutip.Qobj full"
    data = _random_not_singular(15, random_generator)
    A = qutip.Qobj(data)
    b = A.full()
    assert np.all(b == data)


def test_QobjNorm(random_generator):
    "qutip.Qobj norm"
    # vector L2-norm test
    N = 20
    x = random_generator.random(N) + 1j*random_generator.random(N)
    A = qutip.Qobj(x)
    np.testing.assert_allclose(A.norm(), scipy.linalg.norm(x, 2), atol=1e-12)
    # vector max (inf) norm test
    np.testing.assert_allclose(A.norm('max'), scipy.linalg.norm(x, np.inf),
                               atol=1e-12)
    # operator frobius norm
    x = (random_generator.random((N, N))
         + 1j * random_generator.random((N, N)))
    A = qutip.Qobj(x)
    np.testing.assert_allclose(A.norm('fro'), scipy.linalg.norm(x, 'fro'),
                               atol=1e-12)
    # operator trace norm
    a = qutip.rand_herm(10, density=0.25, seed=random_generator)
    np.testing.assert_allclose(a.norm(), (a*a.dag()).sqrtm().tr().real)
    b = (
        qutip.rand_herm(10, density=0.25, seed=random_generator)
        - 1j * qutip.rand_herm(10, density=0.25, seed=random_generator)
    )
    np.testing.assert_allclose(b.norm(), (b*b.dag()).sqrtm().tr().real)


def test_QobjPurity():
    "Tests the purity method of `qutip.Qobj`"
    psi = qutip.basis(2, 1)
    # check purity of pure ket state
    np.testing.assert_allclose(psi.purity(), 1)
    # check purity of pure ket state (superposition)
    psi2 = qutip.basis(2, 0)
    psi_tot = (psi+psi2).unit()
    np.testing.assert_allclose(psi_tot.purity(), 1)
    # check purity of density matrix of pure state
    np.testing.assert_allclose(qutip.ket2dm(psi_tot).purity(), 1)
    # check purity of maximally mixed density matrix
    rho_mixed = (qutip.ket2dm(psi) + qutip.ket2dm(psi2)).unit()
    np.testing.assert_allclose(rho_mixed.purity(), 0.5)


def test_QobjPermute(datatype, random_generator):
    "qutip.Qobj permute"
    A = qutip.basis(3, 0, dtype=datatype)
    B = qutip.basis(5, 4, dtype=datatype)
    C = qutip.basis(4, 2, dtype=datatype)
    psi = qutip.tensor(A, B, C)
    psi2 = psi.permute([2, 0, 1])
    assert psi2 == qutip.tensor(C, A, B)

    psi_bra = psi.dag()
    psi2_bra = psi_bra.permute([2, 0, 1])
    assert psi2_bra == qutip.tensor(C, A, B).dag()

    A = qutip.fock_dm(3, 0, dtype=datatype)
    B = qutip.fock_dm(5, 4, dtype=datatype)
    C = qutip.fock_dm(4, 2, dtype=datatype)
    rho = qutip.tensor(A, B, C)
    rho2 = rho.permute([2, 0, 1])
    assert rho2 == qutip.tensor(C, A, B)

    for _ in range(3):
        A = qutip.rand_ket(3, dtype=datatype, seed=random_generator)
        B = qutip.rand_ket(4, dtype=datatype, seed=random_generator)
        C = qutip.rand_ket(5, dtype=datatype, seed=random_generator)
        psi = qutip.tensor(A, B, C)
        psi2 = psi.permute([1, 0, 2])
        assert psi2 == qutip.tensor(B, A, C)

        psi_bra = psi.dag()
        psi2_bra = psi_bra.permute([1, 0, 2])
        assert psi2_bra == qutip.tensor(B, A, C).dag()

    for _ in range(3):
        A = qutip.rand_dm(3, dtype=datatype, seed=random_generator)
        B = qutip.rand_dm(4, dtype=datatype, seed=random_generator)
        C = qutip.rand_dm(5, dtype=datatype, seed=random_generator)
        rho = qutip.tensor(A, B, C)
        rho2 = rho.permute([1, 0, 2])
        assert rho2 == qutip.tensor(B, A, C)

        rho_vec = qutip.operator_to_vector(rho)
        rho2_vec = rho_vec.permute([[1, 0, 2], [4, 3, 5]])
        assert rho2_vec == qutip.operator_to_vector(qutip.tensor(B, A, C))

        rho_vec_bra = qutip.operator_to_vector(rho).dag()
        rho2_vec_bra = rho_vec_bra.permute([[1, 0, 2], [4, 3, 5]])
        assert (rho2_vec_bra
                == qutip.operator_to_vector(qutip.tensor(B, A, C)).dag())

    for _ in range(3):
        super_dims = [3, 5, 4]
        U = qutip.rand_unitary(super_dims, dtype=datatype, seed=random_generator)
        Unew = U.permute([2, 1, 0])
        S_tens = qutip.to_super(U)
        S_tens_new = qutip.to_super(Unew)
        assert S_tens_new == S_tens.permute([[2, 1, 0], [5, 4, 3]])


def test_KetType():
    "qutip.Qobj ket type"

    psi = qutip.basis(2, 1)

    assert psi.isket
    assert not psi.isbra
    assert not psi.isoper
    assert not psi.issuper

    psi = qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 0))

    assert psi.isket
    assert not psi.isbra
    assert not psi.isoper
    assert not psi.issuper


def test_BraType():
    "qutip.Qobj bra type"

    psi = qutip.basis(2, 1).dag()
    assert not psi.isket
    assert psi.isbra
    assert not psi.isoper
    assert not psi.issuper

    psi = qutip.tensor(qutip.basis(2, 1).dag(), qutip.basis(2, 0).dag())
    assert not psi.isket
    assert psi.isbra
    assert not psi.isoper
    assert not psi.issuper


def test_OperType():
    "qutip.Qobj operator type"

    psi = qutip.basis(2, 1)
    rho = psi * psi.dag()

    assert not rho.isket
    assert not rho.isbra
    assert rho.isoper
    assert not rho.issuper


def test_SuperType():
    "qutip.Qobj superoperator type"

    psi = qutip.basis(2, 1)
    rho = psi * psi.dag()

    sop = qutip.spre(rho)

    assert not sop.isket
    assert not sop.isbra
    assert not sop.isoper
    assert sop.issuper

    sop = qutip.spost(rho)

    assert not sop.isket
    assert not sop.isbra
    assert not sop.isoper
    assert sop.issuper


@pytest.mark.parametrize("dimension", [2, 4, 8])
@pytest.mark.parametrize("conversion", [
    pytest.param(qutip.to_super, id='to_super'),
    pytest.param(qutip.to_choi, id='to_choi'),
    pytest.param(qutip.to_chi, id='to_chi'),
])
def test_dag_preserves_superrep(dimension, conversion, random_generator):
    """
    Checks that dag() preserves superrep.
    """
    qobj = conversion(qutip.rand_super_bcsz(dimension, seed=random_generator))
    assert qobj.superrep == qobj.dag().superrep


@pytest.mark.parametrize("superrep", ["super", "choi", "chi"])
@pytest.mark.parametrize(["operation", "check_op", "check_scalar"], [
    pytest.param(operator.add, True, True, id='add'),
    pytest.param(operator.sub, True, True, id='sub'),
    pytest.param(operator.mul, True, True, id='mul'),
    pytest.param(operator.truediv, False, True, id='div'),
    pytest.param(qutip.tensor, True, False, id='tensor'),
])
def test_arithmetic_preserves_superrep(superrep,
                                       operation, check_op, check_scalar,
                                       random_generator):
    """
    Checks that binary ops preserve 'superrep'.

    .. note::

        The random superoperators are not chosen in a way that reflects the
        structure of that superrep, but are simply random matrices.
    """
    dims = [[[2], [2]], [[2], [2]]]
    shape = (4, 4)
    S1 = qutip.Qobj(
        random_generator.random(shape), superrep=superrep, dims=dims
    )
    S2 = qutip.Qobj(
        random_generator.random(shape), superrep=superrep, dims=dims
    )
    x = random_generator.random()

    check_list = []
    if check_op:
        check_list.append(operation(S1, S2))
    if check_scalar:
        check_list.append(operation(S1, x))
    if check_op and check_scalar:
        check_list.append(operation(x, S2))

    for S in check_list:
        assert S.issuper
        assert S.type == "super"
        assert S.superrep == superrep


def test_isherm_skew(random_generator):
    """
    mul and tensor of skew-Hermitian operators report ``isherm = True``.
    """
    iH = 1j * qutip.rand_herm(5, seed=random_generator)
    assert_hermicity(iH, False)
    assert_hermicity(iH * iH, True)
    assert_hermicity(qutip.tensor(iH, iH), True)


def test_super_tensor_operket(random_generator):
    """
    Tensor: Checks that super_tensor respects states.
    """
    rho1 = qutip.rand_dm(5, seed=random_generator)
    rho2 = qutip.rand_dm(7, seed=random_generator)
    qutip.operator_to_vector(rho1)
    qutip.operator_to_vector(rho2)


def test_super_tensor_property(random_generator):
    """
    Tensor: Super_tensor correctly tensors on underlying spaces.
    """
    U1 = qutip.rand_unitary(3, seed=random_generator)
    U2 = qutip.rand_unitary(5, seed=random_generator)
    U = qutip.tensor(U1, U2)
    S_tens = qutip.to_super(U)
    S_supertens = qutip.super_tensor(qutip.to_super(U1), qutip.to_super(U2))
    assert S_tens == S_supertens
    assert S_supertens.superrep == 'super'


def test_composite_oper(random_generator):
    """
    Composite: Tests compositing unitaries and superoperators.
    """
    U1 = qutip.rand_unitary(3, seed=random_generator)
    U2 = qutip.rand_unitary(5, seed=random_generator)
    S1 = qutip.to_super(U1)
    S2 = qutip.to_super(U2)
    S3 = qutip.rand_super(4, seed=random_generator)
    S4 = qutip.rand_super(7, seed=random_generator)

    assert qutip.composite(U1, U2) == qutip.tensor(U1, U2)
    assert qutip.composite(S3, S4) == qutip.super_tensor(S3, S4)
    assert qutip.composite(U1, S4) == qutip.super_tensor(S1, S4)
    assert qutip.composite(S3, U2) == qutip.super_tensor(S3, S2)


def test_composite_vec(random_generator):
    """
    Composite: Tests compositing states and density operators.
    """
    k1 = qutip.rand_ket(5, seed=random_generator)
    k2 = qutip.rand_ket(7, seed=random_generator)
    r1 = qutip.operator_to_vector(qutip.ket2dm(k1))
    r2 = qutip.operator_to_vector(qutip.ket2dm(k2))

    r3 = qutip.operator_to_vector(qutip.rand_dm(3, seed=random_generator))
    r4 = qutip.operator_to_vector(qutip.rand_dm(4, seed=random_generator))

    assert qutip.composite(k1, k2) == qutip.tensor(k1, k2)
    assert qutip.composite(r3, r4) == qutip.super_tensor(r3, r4)
    assert qutip.composite(k1, r4) == qutip.super_tensor(r1, r4)
    assert qutip.composite(r3, k2) == qutip.super_tensor(r3, r2)

# TODO: move out to a more appropriate module.


def trunc_neg_case(qobj, method, expected=None):
    pos_qobj = qobj.trunc_neg(method=method)
    assert all(energy > -1e-8 for energy in pos_qobj.eigenenergies())
    np.testing.assert_allclose(pos_qobj.tr(), 1)
    if expected is not None:
        test_array = pos_qobj.full()
        exp_array = expected.full()
        np.testing.assert_allclose(test_array, exp_array)


class TestTruncNeg:
    """Test qutip.Qobj.trunc_neg for several different cases."""
    def test_positive_operator(self, random_generator):
        trunc_neg_case(qutip.rand_dm(5, seed=random_generator), 'clip')
        trunc_neg_case(qutip.rand_dm(5, seed=random_generator), 'sgs')

    def test_diagonal_operator(self):
        to_test = qutip.Qobj(np.diag([1.1, 0, -0.1]))
        expected = qutip.Qobj(np.diag([1.0, 0.0, 0.0]))
        trunc_neg_case(to_test, 'clip', expected)
        trunc_neg_case(to_test, 'sgs', expected)

    def test_nondiagonal_operator(self, random_generator):
        U = qutip.rand_unitary(3, seed=random_generator)
        to_test = U * qutip.Qobj(np.diag([1.1, 0, -0.1])) * U.dag()
        expected = U * qutip.Qobj(np.diag([1.0, 0.0, 0.0])) * U.dag()
        trunc_neg_case(to_test, 'clip', expected)
        trunc_neg_case(to_test, 'sgs', expected)

    def test_sgs_known_good(self):
        trunc_neg_case(qutip.Qobj(np.diag([3./5, 1./2, 7./20, 1./10, -11./20])),
                       'sgs',
                       qutip.Qobj(np.diag([9./20, 7./20, 1./5, 0, 0])))


def test_cosm(random_generator):
    """
    Test qutip.Qobj: cosm
    """
    A = qutip.rand_herm(5, seed=random_generator)
    B = A.cosm().full()
    C = scipy.linalg.cosm(A.full())
    np.testing.assert_allclose(B, C, atol=1e-14)


def test_sinm(random_generator):
    """
    Test qutip.Qobj: sinm
    """
    A = qutip.rand_herm(5, seed=random_generator)
    B = A.sinm().full()
    C = scipy.linalg.sinm(A.full())
    np.testing.assert_allclose(B, C, atol=1e-14)


@pytest.mark.parametrize("sub_dimensions", ([2], [2, 2], [2, 3], [3, 5, 2]))
def test_dual_channel(sub_dimensions, random_generator, n_trials=50):
    """
    qutip.Qobj: dual_chan() preserves inner products with arbitrary density ops.
    """
    S = qutip.rand_super_bcsz(np.prod(sub_dimensions), seed=random_generator)
    S.dims = [[sub_dimensions, sub_dimensions],
              [sub_dimensions, sub_dimensions]]
    S = qutip.to_super(S)
    left_dims, right_dims = S.dims

    # Assume for the purposes of the test that S maps square operators to
    # square operators.
    in_dim = np.prod(right_dims[0])
    out_dim = np.prod(left_dims[0])

    S_dual = qutip.to_super(S.dual_chan())

    primals = []
    duals = []

    for _ in range(n_trials):
        X = qutip.rand_dm(out_dim, seed=random_generator)
        X.dims = left_dims
        X = qutip.operator_to_vector(X)
        Y = qutip.rand_dm(in_dim, seed=random_generator)
        Y.dims = right_dims
        Y = qutip.operator_to_vector(Y)

        primals.append(X.dag() * S * Y)
        duals.append(X.dag() * S_dual.dag() * Y)

    np.testing.assert_allclose(primals, duals)


def test_call(random_generator):
    """
    Test qutip.Qobj: Call
    """
    # Make test objects.
    psi = qutip.rand_ket(3, seed=random_generator)
    rho = qutip.rand_dm(3, seed=random_generator)
    U = qutip.rand_unitary(3, seed=random_generator)
    S = qutip.rand_super_bcsz(3, seed=random_generator)

    # Case 0: oper(ket).
    assert U(psi) == U * psi
    # Case 1: oper(oper). Should raise TypeError.
    with pytest.raises(TypeError):
        U(rho)
    # Case 2: super(ket).
    expected = qutip.vector_to_operator(S*qutip.operator_to_vector(psi.proj()))
    assert S(psi) == expected
    # Case 3: super(oper).
    expected = qutip.vector_to_operator(S * qutip.operator_to_vector(rho))
    assert S(rho) == expected
    # Case 4: super(super). Should raise TypeError.
    with pytest.raises(TypeError):
        S(S)


def test_mat_elem(random_generator):
    """
    Test qutip.Qobj: Compute matrix elements
    """
    for _ in range(30):
        N = 20
        H = qutip.rand_herm(N, density=0.2, seed=random_generator)
        L = qutip.rand_ket(N, density=0.3, seed=random_generator)
        Ld = L.dag()
        R = qutip.rand_ket(N, density=0.3, seed=random_generator)
        ans = Ld * H * R
        # bra-ket
        out1 = H.matrix_element(Ld, R)
        # ket-ket
        out2 = H.matrix_element(Ld, R)
        assert abs(ans - out1) < 1e-14
        assert abs(ans - out2) < 1e-14


def test_projection(random_generator):
    """
    Test qutip.Qobj: Projection operator
    """
    for _ in range(10):
        N = 5
        K = qutip.rand_ket([N, N], density=0.75, seed=random_generator)
        B = K.dag()
        ans = K * K.dag()
        out1 = K.proj()
        out2 = B.proj()
        assert out1 == ans
        assert out2 == ans


def test_overlap(random_generator):
    """
    Test qutip.Qobj: Overlap (inner product)
    """
    for _ in range(10):
        N = 10
        A = qutip.rand_ket(N, density=0.75, seed=random_generator)
        Ad = A.dag()
        B = qutip.rand_ket(N, density=0.75, seed=random_generator)
        Bd = B.dag()
        ans = A.dag() * B
        np.testing.assert_allclose(A.overlap(B), ans)
        np.testing.assert_allclose(Ad.overlap(B), ans)
        np.testing.assert_allclose(Ad.overlap(Bd), ans)
        np.testing.assert_allclose(A.overlap(Bd), np.conj(ans))


def test_unit(random_generator):
    """
    Test qutip.Qobj: unit
    """
    psi = (
        10 * random_generator.standard_normal() * qutip.basis(2, 0)
        - 10j * random_generator.standard_normal() * qutip.basis(2, 1)
    )
    psi2 = psi.unit()
    psi.unit(inplace=True)
    assert psi == psi2
    np.testing.assert_allclose(np.linalg.norm(psi.full()), 1.0)


def test_trace():
    sz = qutip.sigmaz()
    assert sz.tr() == 0


def test_no_real_casting():
    sz = qutip.sigmaz()
    assert isinstance(sz.tr(), float)
    with qutip.CoreOptions(auto_real_casting=False):
        assert isinstance(sz.tr(), complex)


@pytest.mark.parametrize('inplace', [True, False], ids=['inplace', 'new'])
@pytest.mark.parametrize(['expanded', 'contracted'], [
    pytest.param([[1, 2, 2], [1, 2, 2]], [[2, 2], [2, 2]], id='op'),
    pytest.param([[2, 1, 1], [2, 1, 1]], [[2], [2]], id='op'),
    pytest.param([[5, 5], [5, 5]], [[5, 5], [5, 5]], id='op,unchanged'),
    pytest.param([[5], [5]], [[5], [5]], id='op,unchanged'),
    pytest.param([[5, 1, 3, 1], [5, 2, 3, 1]], [[5, 1, 3], [5, 2, 3]],
                 id='mixed'),
    pytest.param([[2, 1, 2], [2, 2, 2]], [[2, 1, 2], [2, 2, 2]],
                 id='mixed,unchanged'),
    pytest.param([[2, 2, 2], [1, 2, 2]], [[2, 2, 2], [1, 2, 2]],
                 id='mixed,unchanged'),
    pytest.param([[2, 2, 1], [1]], [[2, 2], [1]], id='ket'),
    pytest.param([[1, 2, 1], [1]], [[2], [1]], id='ket'),
    pytest.param([[2, 3, 4], [1]], [[2, 3, 4], [1]],
                 id='ket,unchanged'),
    pytest.param([[1], [2, 2, 1]], [[1], [2, 2]], id='bra'),
    pytest.param([[1], [1, 2, 1]], [[1], [2]], id='bra'),
    pytest.param([[1], [2, 3, 4]], [[1], [2, 3, 4]],
                 id='bra,unchanged'),
    pytest.param([[[2, 1, 1], [2, 1, 1]], [1]], [[[2], [2]], [1]],
                 id='operket'),
    pytest.param([[1], [[2, 1, 1], [2, 1, 1]]], [[1], [[2], [2]]],
                 id='operbra'),
])
def test_contract(expanded, contracted, inplace, random_generator):
    shape = (np.prod(contracted[0]), np.prod(contracted[1]))
    data = random_generator.random(shape) + 1j*random_generator.random(shape)
    qobj = qutip.Qobj(data, dims=expanded)
    assert qobj.dims == expanded
    out = qobj.contract(inplace=inplace)
    if inplace:
        assert out is qobj
    else:
        assert out is not qobj
    assert out.dims == contracted
    assert out.shape == qobj.shape
    assert np.all(out.full() == qobj.full())


@pytest.mark.parametrize('inplace', [True, False], ids=['inplace', 'new'])
@pytest.mark.parametrize(['indims', 'outdims'], [
    pytest.param([[1, 2, 2], [1, 2, 2]], [[2, 2], [2, 2]], id='op'),
    pytest.param([[2, 1, 1], [2, 1, 1]], [[2], [2]], id='op'),
    pytest.param([[5, 5], [5, 5]], [[5, 5], [5, 5]], id='op,unchanged'),
    pytest.param([[5], [5]], [[5], [5]], id='op,unchanged'),
    pytest.param([[2, 2], [2, 1]], [[2, 2], [2]], id='op-times-vec'),
    pytest.param([[5, 1, 3, 1], [5, 2, 3, 1]], [[5, 3], [5, 2, 3]],
                 id='mixed'),
    pytest.param([[2, 1, 2], [2, 2, 2]], [[2, 2], [2, 2, 2]],
                 id='mixed'),
    pytest.param([[2, 2, 2], [1, 2, 2]], [[2, 2, 2], [2, 2]],
                 id='mixed'),
    pytest.param([[2, 2, 1], [1]], [[2, 2], [1]], id='ket'),
    pytest.param([[1, 2, 1], [1]], [[2], [1]], id='ket'),
    pytest.param([[2, 3, 4], [1]], [[2, 3, 4], [1]],
                 id='ket,unchanged'),
    pytest.param([[1], [2, 2, 1]], [[1], [2, 2]], id='bra'),
    pytest.param([[1], [1, 2, 1]], [[1], [2]], id='bra'),
    pytest.param([[1], [2, 3, 4]], [[1], [2, 3, 4]],
                 id='bra,unchanged'),
    pytest.param([[[2, 1], [1, 2]], [1]], [[[2], [2]], [1]],
                 id='operket'),
    pytest.param([[1], [[2, 1, 1], [2, 1, 1]]], [[1], [[2], [2]]],
                 id='operbra'),
    pytest.param([[[2, 1, 1], [1, 2, 1]], [[3, 4], [1]]],
                 [[[2], [2]], [[3, 4], [1]]], id='super')
])
def test_drop_scalar_dims(indims, outdims, inplace, random_generator):
    shape = (np.prod(flatten(indims[0])), np.prod(flatten(indims[1])))
    data = random_generator.random(shape) + 1j*random_generator.random(shape)
    qobj = qutip.Qobj(data, dims=indims)
    assert qobj.dims == indims
    out = qobj.drop_scalar_dims(inplace=inplace)
    if inplace:
        assert out is qobj
    else:
        assert out is not qobj
    assert out.dims == outdims
    assert out.shape == qobj.shape
    assert np.all(out.full() == qobj.full())


@pytest.mark.parametrize(["shape"], [
    pytest.param((5, 1), id='ket'),
    pytest.param((5, 2), id='tall'),
    pytest.param((1, 5), id='bra'),
    pytest.param((2, 5), id='wide'),
    pytest.param((3, 3), id='oper'),
])
def test_sum_zero(shape, random_generator):
    data = random_generator.random(shape) + 1j*random_generator.random(shape)
    qobj = qutip.Qobj(data)
    assert qobj + 0 == qobj
    assert qobj - 0 == qobj
    assert 0 + qobj == qobj
    assert 0 - qobj == -qobj


@pytest.mark.parametrize(["shape"], [
    pytest.param((5, 1), id='ket'),
    pytest.param((5, 2), id='tall'),
    pytest.param((1, 5), id='bra'),
    pytest.param((2, 5), id='wide'),
    pytest.param((3, 3), id='oper'),
])
def test_sum_buildin(shape, random_generator):
    data = random_generator.random(shape) + 1j*random_generator.random(shape)
    qobj = qutip.Qobj(data)
    assert sum([qobj, 2 * qobj, -qobj]) == 2 * qobj


def test_groundstate(random_generator):
    eigenvals = np.sort(random_generator.random(10))
    eigenvals[1:] += 0.1  # Ensure no degenerate groundstate
    qobj = qutip.rand_herm(
        10, distribution="eigen",
        eigenvalues=eigenvals,
        seed=random_generator,
    )
    groundenergy, groundstate = qobj.groundstate()
    assert groundenergy == pytest.approx(eigenvals[0])
    assert qutip.expect(qobj, groundstate) == pytest.approx(eigenvals[0])
    assert groundstate.overlap(groundstate) == pytest.approx(1)

    with pytest.warns(UserWarning) as warning:
        qutip.qeye(5).groundstate()
    assert "degenerate" in warning[0].message.args[0]


@pytest.mark.filterwarnings(
    "ignore::scipy.sparse.SparseEfficiencyWarning"
)
def test_data_as():
    qobj = qutip.qeye(2, dtype="CSR")

    # By default, `Qobj.data_as` returns csr_matrix for
    # CSR data type despite sparse array based internal backing
    # of CSR (as long as the minimum SciPy version supports it)
    assert scipy.sparse.isspmatrix_csr(qobj.data_as())
    assert scipy.sparse.isspmatrix_csr(qobj.data_as("csr_matrix"))
    assert scipy.sparse.isspmatrix_csr(qobj.data_as(copy=False))
    # Test array representation
    csr_arr = qobj.data_as("csr_array")
    assert isinstance(csr_arr, scipy.sparse.csr_array)

    with pytest.raises(ValueError) as err:
        qobj.data_as("ndarray")
    assert "csr_matrix" in str(err.value)

    qobj.data_as(copy=False)[0, 0] = 0
    qobj.data_as(copy=True)[0, 1] = 2
    assert qobj == qutip.num(2, dtype="CSR")

    qobj = qutip.qeye(2, dtype="Dense")

    assert isinstance(qobj.data_as("ndarray"), np.ndarray)
    assert isinstance(qobj.data_as(copy=False), np.ndarray)

    qobj.data_as(copy=False)[0, 0] = 0
    qobj.data_as(copy=True)[0, 1] = 2
    assert qobj == qutip.num(2, dtype="Dense")
    with pytest.raises(ValueError) as err:
        qobj.data_as("csr_matrix")
    assert "ndarray" in str(err.value)

    qobj = qutip.qeye(2, dtype="Dia")
    # By default, `Qobj.data_as` returns dia_matrix for
    # Dia data type despite sparse array based internal backing
    # of Dia (as long as the minimum SciPy version supports it)
    assert scipy.sparse.isspmatrix_dia(qobj.data_as())
    assert scipy.sparse.isspmatrix_dia(qobj.data_as("dia_matrix"))
    assert scipy.sparse.isspmatrix_dia(qobj.data_as(copy=False))
    # Test array representation
    dia_arr = qobj.data_as("dia_array")
    assert isinstance(dia_arr, scipy.sparse.dia_array)

    qobj.data_as(copy=False).data[:, 0] = 0
    qobj.data_as(copy=True).data[:, 0] = 2
    assert qobj == qutip.num(2, dtype="Dia")
    with pytest.raises(ValueError) as err:
        qobj.data_as("ndarray")
    assert "dia_matrix" in str(err.value)


@pytest.mark.parametrize(
    ("auto_tidyup_dims", "factory", "expected_shape"),
    [
        pytest.param(
            True,
            lambda: qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1)),
            (2, 2, 1),
            id="ket-auto-tidyup",
        ),
        pytest.param(
            False,
            lambda: qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1)),
            (2, 2, 1, 1),
            id="ket-no-auto-tidyup",
        ),
        pytest.param(
            False,
            lambda: qutip.tensor(qutip.qeye(2), qutip.qeye(3), qutip.qeye(1)),
            (2, 3, 1, 2, 3, 1),
            id="operator-no-auto-tidyup",
        ),
        pytest.param(
            False,
            lambda: qutip.to_super(
                qutip.tensor(qutip.qeye(2), qutip.qeye(3), qutip.qeye(1))
            ),
            (2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1),
            id="super-no-auto-tidyup",
        ),
    ],
)
def test_full_tensor(auto_tidyup_dims, factory, expected_shape):
    with qutip.CoreOptions(auto_tidyup_dims=auto_tidyup_dims):
        qobj = factory()
        tensor = qobj.full_tensor()

    assert isinstance(tensor, np.ndarray)
    assert tensor.shape == expected_shape


@pytest.mark.parametrize('dtype', ["CSR", "Dense", "Dia"])
def test_qobj_dtype(dtype):
    obj = qutip.qeye(2, dtype=dtype)
    assert obj.dtype == qutip.data.to.parse(dtype)


@pytest.mark.parametrize('dtype', ["CSR", "Dense", "Dia"])
def test_dtype_in_info_string(dtype):
    obj = qutip.qeye(2, dtype=dtype)
    assert dtype.lower() in str(obj).lower()


def test_constructing_op_from_states():
    obj = qutip.basis(2, dtype="Dense")
    assert (obj @ obj.dag()).dtype == qutip.data.to.parse("csr")
    obj = qutip.basis(2, 0, dtype="Dense") + qutip.basis(2, 1, dtype="Dense")
    assert (obj @ obj.dag()).dtype == qutip.data.to.parse("Dense")


@pytest.mark.parametrize(["state", "expected", "kwargs"], [
        (qutip.basis([2, 2, 2], [1, 1, 0]), "(1+0j) |110>", {}),
        (qutip.basis([2, 2, 2], [1, 1, 0]).dag(), "(1-0j) <110|", {}),
        (qutip.basis([5, 5, 5], [4, 0, 2]), "(1+0j) |4, 0, 2>", {}),
        (qutip.ket("1011001"), "(1+0j) |1011001>", {}),
        (qutip.bell_state("00"), "(0.70711+0j) |11> + (0.70711+0j) |00>",
            {"decimal_places": 5}),
        (0*qutip.basis(2, 0), "0", {}),
        (qutip.enr_fock([3, 3], 2, [1, 1]), "(1+0j) |1, 1>", {}),
])
def test_basis_expansion(state: qutip.Qobj, expected: str, kwargs: dict):
    result = state.basis_expansion(**kwargs)

    assert result == expected


@pytest.mark.parametrize(["value", "expected"], [
    pytest.param(-1.115e-6, r"-1.115\times10^{ -6 }", id="small-negative"),
    pytest.param(1e5, r"1.000\times10^{ 5 }", id="large"),
    pytest.param(5e-4, r"5.000\times10^{ -4 }", id="small"),
    pytest.param(2.5, "2.500", id="plain"),
    pytest.param(3.0, "3", id="integral"),
    pytest.param(0, "0", id="zero"),
])
def test_latex_real(value, expected):
    """Values outside [0.001, 1000) are rendered in scientific notation.

    ``\\times`` must survive as a LaTeX macro; written without a raw string the
    ``\\t`` becomes a tab and the macro renders as a stray ``imes``.
    """
    assert qutip.core.qobj._latex_real(value) == expected


def test_repr_latex_scientific_notation():
    """A Qobj whose entries need scientific notation renders \\times, not a tab."""
    latex = qutip.Qobj([[-1.115e-6], [-5.515e-6]])._repr_latex_()

    assert r"\times" in latex
    assert "\t" not in latex


def _latex_body(q):
    """The LaTeX matrix itself, without the header that names the data type."""
    latex = q._repr_latex_()
    return latex[latex.index("$$"):]


def _optional_repr_latex_dtypes():
    dtypes = ["Dense", "CSR", "Dia"]
    try:
        import qutip_jax  # noqa: F401
    except ImportError:
        return dtypes
    return dtypes + ["jax", "jaxdia"]


class _ArrayOnlyData(_data.Data):
    """Data-layer type with ``to_array`` and without ``as_scipy``."""

    def __init__(self, array):
        self._array = np.array(array, dtype=complex, copy=True)
        super().__init__(self._array.shape)

    def to_array(self):
        return self._array.copy()

    def copy(self):
        return _ArrayOnlyData(self._array)


@pytest.mark.parametrize("dtype", ["CSR", "Dia"])
def test_repr_latex_sparse_does_not_densify(dtype):
    """
    Displaying a large sparse Qobj must not build the full dense matrix
    (gh-3202).  A 3000x3000 dense complex128 array needs about 144 MB, so a
    much smaller allocation peak shows that only the displayed entries were
    read.
    """
    import tracemalloc

    q = qutip.qeye(3000).to(dtype)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        body = _latex_body(q)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert r"\ddots" in body
    assert peak < 20 * 1024 ** 2


def test_repr_latex_large_sparse_identity():
    """The original gh-3202 case: a 120000x120000 sparse identity."""
    body = _latex_body(qutip.qeye(120000))
    assert r"\ddots" in body
    assert "1" in body


@pytest.mark.parametrize("dtype", _optional_repr_latex_dtypes())
@pytest.mark.parametrize("shape", [
    (1, 1), (1, 14), (14, 1), (3, 25), (25, 3), (9, 10), (10, 10),
    (11, 11), (12, 7), (7, 12), (20, 20),
])
def test_repr_latex_formats_match_dense(dtype, shape):
    rng = np.random.default_rng(3202)
    dense = qutip.Qobj(
        rng.normal(size=shape) + 1j * rng.normal(size=shape)
    ).to("dense")
    assert _latex_body(dense.to(dtype)) == _latex_body(dense)


def test_repr_latex_data_without_as_scipy():
    rng = np.random.default_rng(3202)
    array = rng.normal(size=(12, 7)) + 1j * rng.normal(size=(12, 7))
    dense = qutip.Qobj(array)
    other = qutip.Qobj(_ArrayOnlyData(array), copy=False, isherm=False)
    assert not hasattr(other.data, "as_scipy")
    assert _latex_body(other) == _latex_body(dense)


def test_repr_latex_jax_formats():
    pytest.importorskip("qutip_jax")
    dense = qutip.qeye(12) + qutip.destroy(12)
    for dtype in ("jax", "jaxdia"):
        converted = dense.to(dtype)
        assert _latex_body(converted) == _latex_body(dense.to("dense"))


def test_repr_latex_jaxdia_does_not_densify():
    pytest.importorskip("qutip_jax")
    import tracemalloc

    q = qutip.qeye(3000).to("jaxdia")
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        body = _latex_body(q)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert r"\ddots" in body
    assert peak < 20 * 1024 ** 2
