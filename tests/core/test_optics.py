import pytest
import numpy as np
import qutip


def test_beam_splitter():
    N = 4
    a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
    a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
    B = qutip.optics.beam_splitter(a1, a2, phi=0.2, theta=np.pi / 2, psi=0.3)
    assert B.isunitary
    n_tot = a1.dag() @ a1 + a2.dag() @ a2
    assert B @ n_tot == n_tot @ B

    # Hong-Ou-Mandel interference on |1, 1>
    B50 = qutip.optics.beam_splitter(a1, a2)
    psi11 = qutip.tensor(qutip.basis(N, 1), qutip.basis(N, 1))
    out = B50 @ psi11
    np.testing.assert_allclose(abs(psi11.overlap(out)) ** 2, 0.0, atol=1e-12)
    p20 = abs(
        qutip.tensor(qutip.basis(N, 2), qutip.basis(N, 0)).overlap(out)
    ) ** 2
    p02 = abs(
        qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 2)).overlap(out)
    ) ** 2
    np.testing.assert_allclose([p20, p02], [0.5, 0.5], atol=1e-12)


@pytest.mark.parametrize(
    "eta, n_th",
    [(1.0, 0.0), (1.0, 0.5), (0.7, 0.0), (0.8, 0.2), (0.0, 0.3)],
)
def test_lossy_thermal_kraus(eta, n_th):
    N = 15
    rho = qutip.coherent_dm(N, 0.5)
    n_op = qutip.num(N)
    n_in = qutip.expect(n_op, rho)
    kraus = qutip.optics.lossy_thermal_kraus(N, eta, n_th)
    out = sum(K @ rho @ K.dag() for K in kraus)
    np.testing.assert_allclose(out.tr(), 1.0, atol=1e-6)
    expected_n = eta * n_in + (1.0 - eta) * n_th
    np.testing.assert_allclose(qutip.expect(n_op, out), expected_n, atol=1e-5)


def test_lossy_thermal_kraus_invalid_and_dtype():
    with pytest.raises(ValueError):
        qutip.optics.lossy_thermal_kraus(4, -0.1, 0.0)
    with pytest.raises(ValueError):
        qutip.optics.lossy_thermal_kraus(4, 1.1, 0.0)
    with pytest.raises(ValueError):
        qutip.optics.lossy_thermal_kraus(4, 0.5, -0.2)
    kraus = qutip.optics.lossy_thermal_kraus(4, 0.8, 0.2, dtype="dense")
    assert all(k.dtype is qutip.data.Dense for k in kraus)


def test_not_in_top_level_namespace():
    assert not hasattr(qutip, "beam_splitter")
    assert not hasattr(qutip, "lossy_thermal_kraus")
