import numpy as np
import pytest

import qutip
from qutip import data as _data
from qutip import CoreOptions
from qutip.testing import random_data
from qutip.core.data.dia import clean_dia

@pytest.fixture(params=[_data.CSR, _data.Dense, _data.Dia], ids=["CSR", "Dense", "Dia"])
def datatype(request):
    return request.param


class Test_isherm:
    tol = 1e-12

    @pytest.mark.repeat(20)
    @pytest.mark.parametrize("density", (0.1, 0.8))
    @pytest.mark.parametrize("size", (10, 100))
    def test_random_equal_structure(
        self, datatype, size, density, random_generator
    ):
        # This is only going to be approximate, as entries generated onto the
        # diagonal will fill only one slot, not two, after addition with the
        # transpose.  The densities are arbitrary, though, so this doesn't
        # matter much.
        nnz = int(0.5 * size*size * density) or 1
        indices = np.triu_indices(size)
        choice = random_generator.choice(indices[0].size, nnz, replace=False)
        indices = (indices[0][choice], indices[1][choice])

        # Real-symmetric matrices.
        base = np.zeros((size, size), dtype=np.complex128)
        base[indices] = random_generator.random(nnz)
        base += base.T.conj()
        base = _data.to(datatype, _data.create(base))
        assert _data.isherm(base)

        # Complex Hermitian matrices
        base = np.zeros((size, size), dtype=np.complex128)
        base[indices] = (
            random_generator.random(nnz)
            + 1j * random_generator.random(nnz)
        )
        base += base.T.conj()
        base = _data.to(datatype, _data.create(base))
        assert _data.isherm(base)

        # Complex skew-Hermitian matrices
        base = np.zeros((size, size), dtype=np.complex128)
        base[indices] = (
            random_generator.random(nnz)
            + 1j * random_generator.random(nnz)
        )
        base += base.T
        base = _data.to(datatype, _data.create(base))
        assert not _data.isherm(base)

    @pytest.mark.parametrize("cols", (2, 4))
    @pytest.mark.parametrize("rows", (1, 5))
    def test_nonsquare_shapes(self, datatype, rows, cols, random_generator):
        real = _data.to(
            datatype, _data.create(random_generator.random((rows, cols)))
        )
        assert not _data.isherm(real, self.tol)
        assert not _data.isherm(real.transpose(), self.tol)

        imag = _data.to(
            datatype, _data.create((
                random_generator.random((rows, cols))
                + 1j * random_generator.random((rows, cols))
            )),
        )
        assert not _data.isherm(imag, self.tol)
        assert not _data.isherm(imag.transpose(), self.tol)

    def test_diagonal_elements(self, datatype, random_generator):
        n = 10
        base = _data.to(
            datatype,
            _data.create(np.diag(random_generator.random(n)))
        )
        assert _data.isherm(base, tol=self.tol)
        assert not _data.isherm(_data.mul(base, 1j), tol=self.tol)

    def test_compare_implicit_zero_structure(self, datatype):
        """
        Regression test for gh-1350, comparing explicitly stored values in the
        matrix (but below the tolerance for allowable Hermicity) to implicit
        zeros.
        """

        with CoreOptions(auto_tidyup=False):
            base = _data.to(
                datatype,
                _data.create(np.array([[1, self.tol * 1e-3j], [0, 1]]))
            )
        # If this first line fails, the zero has been stored explicitly and so
        # the test is invalid.
        assert np.count_nonzero(base.to_array()) == 3
        assert _data.isherm(base, tol=self.tol)
        assert _data.isherm(base.transpose(), tol=self.tol)

        # A similar test if the structures are different, but it's not
        # Hermitian.
        base = _data.to(datatype, _data.create(np.array([[1, 1j], [0, 1]])))
        assert np.count_nonzero(base.to_array()) == 3
        assert not _data.isherm(base, tol=self.tol)
        assert not _data.isherm(base.transpose(), tol=self.tol)

        # Catch possible edge case where it shouldn't be Hermitian, but faulty
        # loop logic doesn't fully compare all rows.
        base = _data.to(
            datatype,
            _data.create(
                np.array(
                    [
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 0, 0],
                    ],
                    dtype=np.complex128,
                )
            ),
        )
        assert np.count_nonzero(base.to_array()) == 1
        assert not _data.isherm(base, tol=self.tol)
        assert not _data.isherm(base.transpose(), tol=self.tol)

    @pytest.mark.parametrize("density", np.linspace(0.2, 1, 17))
    def test_compare_implicit_zero_random(
        self, datatype, density, random_generator
    ):
        """
        Regression test of gh-1350.

        Larger matrices where all off-diagonal elements are below the
        absolute tolerance, so everything should always appear Hermitian, but
        with random patterns of non-zero elements.  It doesn't matter that it
        isn't Hermitian if scaled up; everything is below absolute tolerance,
        so it should appear so.  We also set the diagonal to be larger to the
        tolerance to ensure isherm can't just compare everything to zero.
        """
        n = 10
        base = self.tol * 1e-2 * (
            random_generator.random((n, n))
            + 1j * random_generator.random((n, n))
        )
        # Mask some values out to zero.
        base[random_generator.random((n, n)) > density] = 0
        np.fill_diagonal(base, self.tol * 1000)
        nnz = np.count_nonzero(base)
        with CoreOptions(auto_tidyup=False):
            base = _data.to(datatype, _data.create(base))
        assert np.count_nonzero(base.to_array()) == nnz
        assert _data.isherm(base, tol=self.tol)
        assert _data.isherm(base.transpose(), tol=self.tol)

        # Similar test when it must be non-Hermitian.  We set the diagonal
        # to be real because we want to test off-diagonal implicit zeros,
        # and having an imaginary first element would automatically fail.
        nnz = 0
        while nnz <= n:
            # Ensure that we don't just have the real diagonal.
            base = self.tol * 1000j * random_generator.random((n, n))
            # Mask some values out to zero.
            base[random_generator.random((n, n)) > density] = 0
            np.fill_diagonal(base, self.tol * 1000)
            nnz = np.count_nonzero(base)
        with CoreOptions(auto_tidyup=False):
            base = _data.to(datatype, _data.create(base))
        assert np.count_nonzero(base.to_array()) == nnz
        assert not _data.isherm(base, tol=self.tol)
        assert not _data.isherm(base.transpose(), tol=self.tol)

    def test_structure_detection(self, datatype):
        base = np.array([[1,1,0],
                         [0,1,1],
                         [1,0,1]])
        base = _data.to(datatype, _data.create(base))
        assert not _data.isherm(base, tol=self.tol)


class Test_isdiag:
    @pytest.mark.parametrize("shape",
        [(10, 1), (2, 5), (5, 2), (5, 5)]
    )
    def test_isdiag(self, shape, datatype):
        mat = np.zeros(shape)
        data = _data.to(datatype, _data.Dense(mat))
        # empty matrices are diagonal
        assert _data.isdiag(data)

        mat[0, 0] = 1
        data = _data.to(datatype, _data.Dense(mat))
        assert _data.isdiag(data)

        mat[1, 0] = 1
        data = _data.to(datatype, _data.Dense(mat))
        assert not _data.isdiag(data)

    @pytest.mark.parametrize("shape", [(2, 5), (5, 2), (5, 5)])
    def test_isdiag_tol(self, shape, datatype):
        mat = np.zeros(shape)
        mat[0, 0] = 1
        mat[1, 0] = 1e-10
        with CoreOptions(auto_tidyup=False):
            data = _data.to(datatype, _data.Dense(mat))
        assert _data.isdiag(data, tol=1e-8)
        assert not _data.isdiag(data, tol=1e-12)

    def test_isdiag_tol_default(self, datatype):
        mat = np.eye(4)
        mat[2, 1] = 1e-10
        with CoreOptions(auto_tidyup=False):
            data = _data.to(datatype, _data.Dense(mat))
            with CoreOptions(atol=1e-8):
                assert _data.isdiag(data)
            with CoreOptions(atol=1e-14):
                assert not _data.isdiag(data)


@pytest.mark.parametrize("datatype", [_data.Dense, _data.CSR, _data.Dia])
@pytest.mark.parametrize("value", [
    pytest.param(complex(np.nan, 0), id="real-nan"),
    pytest.param(complex(0, np.nan), id="imag-nan"),
    pytest.param(complex(np.nan, np.nan), id="complex-nan"),
    pytest.param(complex(np.inf, 0), id="positive-infinity"),
    pytest.param(complex(-np.inf, 0), id="negative-infinity"),
])
def test_iszero_nonfinite(datatype, value):
    matrix = np.array([[value]], dtype=np.complex128)
    if datatype is _data.CSR:
        data = datatype(
            (np.array([value]), np.array([0]), np.array([0, 1])),
            shape=(1, 1), tidyup=False,
        )
    elif datatype is _data.Dia:
        data = datatype((matrix, np.array([0])), shape=(1, 1), tidyup=False)
    else:
        data = datatype(matrix)
    assert not _data.iszero(data)


@pytest.mark.parametrize("datatype", [_data.Dense, _data.CSR, _data.Dia])
def test_iszero_finite_tolerance(datatype):
    tol = 1e-8
    # |value| == tol is exactly at the tolerance boundary; because the
    # comparison is inclusive (<=), it counts as zero.  |value| > tol does not.
    for value, expected in [(0, True), (tol, True), (2 * tol, False)]:
        matrix = np.array([[value]], dtype=np.complex128)
        if datatype is _data.CSR and value != 0:
            data = datatype(
                (np.array([value]), np.array([0]), np.array([0, 1])),
                shape=(1, 1), tidyup=False,
            )
        elif datatype is _data.CSR:
            data = datatype(
                (np.array([], dtype=complex), np.array([], dtype=int),
                 np.array([0, 0])), shape=(1, 1), tidyup=False,
            )
        elif datatype is _data.Dia:
            data = datatype((matrix, np.array([0])), shape=(1, 1), tidyup=False)
        else:
            data = datatype(matrix)
        assert _data.iszero(data, tol=tol) is expected


class TestIsEqual:
    @pytest.fixture(autouse=True)
    def _set_random_generator(self, random_generator):
        self.random_generator = random_generator

    def op_numpy(self, left, right, atol, rtol):
        return np.allclose(left.to_array(), right.to_array(), rtol, atol)

    def rand_dense(shape, random_generator):
        return random_data.random_dense(shape, False, random_generator)

    def rand_diag(shape, random_generator):
        return random_data.random_diag(shape, 0.5, True, random_generator)

    def rand_csr(shape, random_generator):
        return random_data.random_csr(shape, 0.5, True, random_generator)

    @pytest.mark.parametrize("factory", [rand_dense, rand_diag, rand_csr])
    @pytest.mark.parametrize("shape", [(1, 20), (20, 20), (20, 2)])
    def test_same_shape(self, factory, shape):
        atol = 1e-8
        rtol = 1e-6
        A = factory(shape, self.random_generator)
        B = factory(shape, self.random_generator)
        assert _data.isequal(A, A, atol, rtol)
        assert _data.isequal(B, B, atol, rtol)
        assert (
            _data.isequal(A, B, atol, rtol) == self.op_numpy(A, B, atol, rtol)
        )

    @pytest.mark.parametrize("factory", [rand_dense, rand_diag, rand_csr])
    @pytest.mark.parametrize("shapeA", [(1, 10), (9, 9), (10, 2)])
    @pytest.mark.parametrize("shapeB", [(1, 9), (10, 10), (10, 1)])
    def test_different_shape(self, factory, shapeA, shapeB):
        A = factory(shapeA, self.random_generator)
        B = factory(shapeB, self.random_generator)
        assert not _data.isequal(A, B, np.inf, np.inf)

    @pytest.mark.parametrize("rtol", [1e-6, 100])
    @pytest.mark.parametrize("factory", [rand_dense, rand_diag, rand_csr])
    @pytest.mark.parametrize("shape", [(1, 20), (20, 20), (20, 2)])
    def test_rtol(self, factory, shape, rtol):
        mat = factory(shape, self.random_generator)
        assert _data.isequal(mat + mat * (rtol / 10), mat, 1e-14, rtol)
        assert not _data.isequal(mat * (1 + rtol * 10), mat, 1e-14, rtol)

    @pytest.mark.parametrize("atol", [1e-14, 1e-6, 100])
    @pytest.mark.parametrize("factory", [rand_dense, rand_diag, rand_csr])
    @pytest.mark.parametrize("shape", [(1, 20), (20, 20), (20, 2)])
    def test_atol(self, factory, shape, atol):
        A = factory(shape, self.random_generator)
        B = factory(shape, self.random_generator)
        assert _data.isequal(A, A + B * (atol / 10), atol, 0)
        assert not _data.isequal(A, A + B * (atol * 10), atol, 0)

    @pytest.mark.parametrize("shape", [(1, 20), (20, 20), (20, 2)])
    def test_csr_mismatch_sort(self, shape):
        A = random_data.random_csr(shape, 0.5, False, self.random_generator)
        B = A.copy().sort_indices()
        assert _data.isequal(A, B)

    @pytest.mark.parametrize("shape", [(1, 20), (20, 20), (20, 2)])
    def test_dia_mismatch_sort(self, shape):
        A = random_data.random_diag(shape, 0.5, False, self.random_generator)
        B = clean_dia(A)
        assert _data.isequal(A, B)

    def test_dia_mismatch_structure(self):
        true_zeros = qutip.qzero(5, dtype="dia")
        diag_of_zeros = qutip.qdiags([0]*5)
        id = qutip.qeye(5, dtype="dia")
        assert true_zeros == diag_of_zeros
        assert id != diag_of_zeros
        assert id != true_zeros
        assert qutip.destroy(3) + qutip.create(3) != qutip.destroy(3)
        assert qutip.destroy(3) + qutip.create(3) != qutip.create(3)
