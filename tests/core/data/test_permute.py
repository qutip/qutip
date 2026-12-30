import numpy as np
import pytest

from qutip.core import data
from qutip.core.data import CSR, Dense, Dia

# (shape of the matrix, tensor shape, axis order, shape of the output).  The
# matrix rows and columns are the leading and trailing axes of the tensor.  The
# orders mix axes between the row and column sides, which is what
# `permute.dimensions` cannot do.
_CASES = [
    pytest.param((4, 4), (2, 2, 2, 2), (0, 1, 2, 3), (4, 4), id="identity"),
    pytest.param((4, 4), (2, 2, 2, 2), (0, 2, 1, 3), (4, 4), id="swap-middle"),
    pytest.param((4, 4), (2, 2, 2, 2), (2, 3, 0, 1), (4, 4), id="swap-sides"),
    pytest.param((2, 12), (2, 3, 4), (2, 0, 1), (4, 6), id="rectangular"),
    pytest.param((6, 6), (3, 2, 2, 3), (3, 1, 2, 0), (6, 6), id="uneven"),
    pytest.param((6, 6), (2, 3, 2, 3), (1, 0, 3, 2), (6, 6), id="within-sides"),
    pytest.param((1, 12), (2, 2, 3), (1, 2, 0), (2, 6), id="row-vector"),
    pytest.param((12, 1), (2, 3, 2), (2, 1, 0), (6, 2), id="column-vector"),
    pytest.param((8, 4), (2, 2, 2, 2, 2), (4, 0, 3, 1, 2), (8, 4), id="5-axes"),
    pytest.param((2, 3), (6,), (0,), (3, 2), id="single-axis"),
]


def _random_matrix(shape, density, rng):
    mask = rng.random(shape) < density
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return np.where(mask, values, 0)


def _reference(array, shape, order, out_shape):
    return array.reshape(shape).transpose(order).reshape(out_shape)


@pytest.mark.parametrize(["in_shape", "shape", "order", "out_shape"], _CASES)
@pytest.mark.parametrize("density", [0.0, 0.05, 0.4, 1.0])
@pytest.mark.parametrize("dtype", [CSR, Dense])
class TestTensorValues:
    def test_matches_numpy(
        self, in_shape, shape, order, out_shape, density, dtype
    ):
        rng = np.random.default_rng(42)
        array = _random_matrix(in_shape, density, rng)
        matrix = data.to(dtype, data.create(array))
        out = data.permute.tensor(matrix, shape, order, out_shape)
        assert isinstance(out, dtype)
        assert out.shape == tuple(out_shape)
        expected = _reference(array, shape, order, out_shape)
        np.testing.assert_array_equal(out.to_array(), expected)


@pytest.mark.parametrize(["in_shape", "shape", "order", "out_shape"], _CASES)
def test_csr_output_is_canonical(in_shape, shape, order, out_shape):
    rng = np.random.default_rng(1234)
    matrix = data.to(CSR, data.create(_random_matrix(in_shape, 0.3, rng)))
    out = data.permute.tensor(matrix, shape, order, out_shape)
    scipy_out = out.as_scipy()
    assert scipy_out.has_sorted_indices
    assert scipy_out.has_canonical_format
    assert scipy_out.nnz == matrix.as_scipy().nnz


def test_csr_does_not_modify_input():
    rng = np.random.default_rng(5)
    array = _random_matrix((4, 4), 0.5, rng)
    matrix = data.to(CSR, data.create(array))
    data.permute.tensor(matrix, (2, 2, 2, 2), (2, 3, 0, 1), (4, 4))
    np.testing.assert_array_equal(matrix.to_array(), array)


def test_inverse_order_restores_matrix():
    rng = np.random.default_rng(6)
    array = _random_matrix((6, 6), 0.3, rng)
    matrix = data.to(CSR, data.create(array))
    order = (3, 1, 2, 0)
    shape = (2, 3, 2, 3)
    moved = data.permute.tensor(matrix, shape, order, (6, 6))
    inverse = tuple(np.argsort(order))
    back_shape = tuple(shape[axis] for axis in order)
    back = data.permute.tensor(moved, back_shape, inverse, (6, 6))
    np.testing.assert_array_equal(back.to_array(), array)


def test_dia_input_gives_csr():
    rng = np.random.default_rng(7)
    array = np.diag(rng.normal(size=4)) + np.diag(rng.normal(size=3), 1)
    matrix = data.to(Dia, data.create(array))
    out = data.permute.tensor(matrix, (2, 2, 2, 2), (2, 3, 0, 1), (4, 4))
    assert isinstance(out, CSR)
    np.testing.assert_array_equal(
        out.to_array(), _reference(array, (2, 2, 2, 2), (2, 3, 0, 1), (4, 4))
    )


def test_large_sparse_matrix_stays_sparse():
    # An operator on 14 qubits: a dense matrix would need 4 GiB, so this only
    # works if the CSR path never builds a dense array.
    size = 2**14
    matrix = data.identity(size, dtype="csr")
    shape = (2,) * 28
    order = tuple(range(14, 28)) + tuple(range(14))
    out = data.permute.tensor(matrix, shape, order, (size, size))
    assert isinstance(out, CSR)
    assert out.as_scipy().nnz == size


@pytest.mark.parametrize("dtype", [CSR, Dense])
@pytest.mark.parametrize(["shape", "order", "out_shape"], [
    pytest.param((2, 2, 2, 2), (0, 1, 2), (4, 4), id="order-too-short"),
    pytest.param((2, 2, 2, 2), (0, 1, 2, 2), (4, 4), id="repeated-axis"),
    pytest.param((2, 2, 2, 2), (0, 1, 2, 4), (4, 4), id="axis-out-of-range"),
    pytest.param((2, 2, 2, 2), (0, 1, 2, 3), (4, 3), id="bad-out-shape"),
    pytest.param((2, 2, 2, 3), (0, 1, 2, 3), (4, 4), id="bad-shape"),
])
def test_bad_arguments_raise(dtype, shape, order, out_shape):
    matrix = data.to(dtype, data.create(np.arange(16.0).reshape(4, 4)))
    with pytest.raises(ValueError):
        data.permute.tensor(matrix, shape, order, out_shape)
