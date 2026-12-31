import itertools

import numpy as np
import pytest

from qutip.core import data
from qutip.core.data import CSR, Dense


def _random(shape, density, rng):
    array = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    array[rng.random(shape) > density] = 0
    return array


def _reference(array, tensor_shape, order, out_shape):
    return array.reshape(tensor_shape).transpose(order).reshape(out_shape)


def _cases():
    # (matrix shape, tensor shape)
    shapes = [
        ((24, 24), (2, 3, 4, 2, 3, 4)),
        ((6, 20), (2, 3, 4, 5)),
        ((12, 6), (3, 2, 2, 2, 3)),
        ((24, 1), (2, 3, 4, 1)),
        ((1, 24), (1, 2, 3, 4)),
        ((4, 6), (2, 1, 2, 3, 2)),
    ]
    for shape, tensor_shape in shapes:
        n = len(tensor_shape)
        for order in itertools.permutations(range(n)):
            new_shape = [tensor_shape[k] for k in order]
            # Every way of reading the new tensor back as a matrix.
            for cut in range(n + 1):
                out_shape = (
                    int(np.prod(new_shape[:cut])),
                    int(np.prod(new_shape[cut:])),
                )
                yield shape, tensor_shape, list(order), out_shape


CASES = list(_cases())


@pytest.mark.parametrize("density", [0.3, 1.0])
@pytest.mark.parametrize(["layer", "function"], [
    pytest.param(CSR, data.permute.tensor_csr, id="CSR"),
    pytest.param(Dense, data.permute.tensor_dense, id="Dense"),
])
def test_tensor_matches_numpy(layer, function, density):
    rng = np.random.default_rng(3144)
    # Sample the permutations to keep the test fast.
    picks = rng.choice(len(CASES), size=400, replace=False)
    for i in picks:
        shape, tensor_shape, order, out_shape = CASES[i]
        array = _random(shape, density, rng)
        matrix = data.to(layer, data.Dense(array))
        out = function(matrix, tensor_shape, order, out_shape)
        assert isinstance(out, layer)
        assert out.shape == out_shape
        np.testing.assert_array_equal(
            out.to_array(), _reference(array, tensor_shape, order, out_shape)
        )
        if layer is CSR:
            # Output must be in canonical form: sorted columns in each row.
            sci = out.as_scipy()
            assert sci.has_sorted_indices
            assert sci.nnz == np.count_nonzero(array)


def test_tensor_dispatch_keeps_type():
    array = _random((6, 6), 0.5, np.random.default_rng(1))
    for layer in [CSR, Dense]:
        out = data.permute.tensor(
            data.to(layer, data.Dense(array)), (2, 3, 2, 3), [3, 1, 2, 0],
            (6, 6),
        )
        assert isinstance(out, layer)


def test_tensor_zero_matrix():
    out = data.permute.tensor_csr(
        data.csr.zeros(6, 4), (2, 3, 4), [2, 0, 1], (4, 6)
    )
    assert out.shape == (4, 6)
    assert data.csr.nnz(out) == 0


@pytest.mark.parametrize(["tensor_shape", "order", "out_shape"], [
    pytest.param((2, 3, 4), [0, 1], (6, 4), id="order too short"),
    pytest.param((2, 3, 4), [0, 1, 1], (6, 4), id="repeated axis"),
    pytest.param((2, 3, 4), [0, 1, 3], (6, 4), id="axis out of range"),
    pytest.param((2, 3, 5), [0, 1, 2], (6, 4), id="wrong tensor size"),
    pytest.param((2, 3, 4), [0, 1, 2], (6, 5), id="wrong output size"),
])
@pytest.mark.parametrize("layer", [CSR, Dense])
def test_tensor_bad_arguments(layer, tensor_shape, order, out_shape):
    matrix = data.to(layer, data.Dense(np.ones((6, 4))))
    with pytest.raises(ValueError):
        data.permute.tensor(matrix, tensor_shape, order, out_shape)
