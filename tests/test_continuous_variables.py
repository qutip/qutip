import pytest
import numpy as np
import qutip


def _two_mode_squeezed_vacuum(r, N=40):
    """|psi> = sqrt(1 - x**2) * sum_n x**n |n, n> with x = tanh(r)."""
    x = np.tanh(r)
    psi = sum(
        x**n * qutip.tensor(qutip.basis(N, n), qutip.basis(N, n))
        for n in range(N)
    )
    return psi.unit()


class TestLogarithmicNegativity:
    # The logarithmic negativity of a two-mode squeezed vacuum with squeezing
    # r is 2 * r, whatever quadrature convention (g) the covariance matrix is
    # written in.

    @pytest.mark.parametrize("g", [np.sqrt(2), 1, 2, 0.5])
    @pytest.mark.parametrize("r", [0.25, 0.5, 1])
    def test_two_mode_squeezed_vacuum_analytic(self, r, g):
        c, s = np.cosh(2 * r), np.sinh(2 * r)
        Z = np.diag([1, -1])
        V = np.block([[c * np.eye(2), s * Z], [s * Z, c * np.eye(2)]]) / g**2
        logneg = qutip.logarithmic_negativity(V, g=g)
        np.testing.assert_allclose(logneg, 2 * r, atol=1e-12)

    # The vacuum sits exactly on the separability boundary, so only use
    # values of g for which the arithmetic is exact.
    @pytest.mark.parametrize("g", [1, 2, 0.5])
    def test_vacuum_is_separable(self, g):
        V = np.eye(4) / g**2
        assert qutip.logarithmic_negativity(V, g=g) == 0

    @pytest.mark.parametrize("g", [np.sqrt(2), 1, 2])
    @pytest.mark.parametrize("r", [0.25, 0.5])
    def test_two_mode_squeezed_vacuum_from_state(self, r, g):
        N = 40
        a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
        a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
        psi = _two_mode_squeezed_vacuum(r, N)
        V = qutip.wigner_covariance_matrix(a1, a2, rho=psi, g=g)
        logneg = qutip.logarithmic_negativity(V, g=g)
        np.testing.assert_allclose(logneg, 2 * r, atol=1e-8)


class TestCorrelationAndCovariance:
    def test_correlation_matrix_operators_and_expect(self):
        N = 6
        a = qutip.destroy(N)
        basis = [a, a.dag()]
        rho = qutip.coherent_dm(N, 0.5 + 0.3j)

        ops = qutip.correlation_matrix(basis)
        assert ops.shape == (2, 2)
        for m in range(2):
            for n in range(2):
                assert ops[m, n] == basis[n] * basis[m]

        vals = qutip.correlation_matrix(basis, rho=rho)
        expected = np.array(
            [[qutip.expect(basis[n] * basis[m], rho) for n in range(2)]
             for m in range(2)]
        )
        np.testing.assert_allclose(vals, expected, atol=1e-12)

    def test_covariance_matrix_symmetrized_and_unsymmetrized(self):
        N = 15
        a = qutip.destroy(N)
        x = (a + a.dag()) / np.sqrt(2)
        p = -1j * (a - a.dag()) / np.sqrt(2)
        basis = [x, p]
        rho = qutip.coherent_dm(N, 0.4 - 0.2j)

        V_sym = qutip.covariance_matrix(basis, rho, symmetrized=True)
        np.testing.assert_allclose(V_sym, 0.5 * np.eye(2), atol=1e-12)

        V_unsym = qutip.covariance_matrix(basis, rho, symmetrized=False)
        expected_unsym = np.array([[0.5, -0.5j], [0.5j, 0.5]])
        np.testing.assert_allclose(V_unsym, expected_unsym, atol=1e-12)

    def test_correlation_matrix_field(self):
        N = 4
        a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
        a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
        vac = qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 0))

        ops = qutip.correlation_matrix_field(a1, a2)
        assert ops.shape == (4, 4)

        C = qutip.correlation_matrix_field(a1, a2, rho=vac)
        expected = np.zeros((4, 4))
        expected[1, 0] = 1.0  # <a1 * a1.dag()>
        expected[3, 2] = 1.0  # <a2 * a2.dag()>
        np.testing.assert_allclose(C, expected, atol=1e-12)

    @pytest.mark.parametrize("g", [np.sqrt(2), 1.0, 2.0])
    def test_correlation_matrix_quadrature_vacuum(self, g):
        N = 4
        a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
        a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
        vac = qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 0))

        ops = qutip.correlation_matrix_quadrature(a1, a2, g=g)
        assert ops.shape == (4, 4)

        R = qutip.correlation_matrix_quadrature(a1, a2, rho=vac, g=g)
        block = np.array([[1.0, -1j], [1j, 1.0]]) / g**2
        expected = np.block([[block, np.zeros((2, 2))],
                             [np.zeros((2, 2)), block]])
        np.testing.assert_allclose(R, expected, atol=1e-12)


class TestWignerCovarianceMatrix:
    @pytest.mark.parametrize("g", [np.sqrt(2), 1.0, 2.0])
    def test_vacuum_covariance_matrix(self, g):
        N = 4
        a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
        a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
        vac = qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 0))

        V = qutip.wigner_covariance_matrix(a1=a1, a2=a2, rho=vac, g=g)
        np.testing.assert_allclose(V, np.eye(4) / g**2, atol=1e-12)

    def test_from_precomputed_R(self):
        N = 4
        a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
        a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
        vac = qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 0))

        R_ops = qutip.correlation_matrix_quadrature(a1, a2)
        V_from_ops = qutip.wigner_covariance_matrix(R=R_ops, rho=vac)
        np.testing.assert_allclose(V_from_ops, 0.5 * np.eye(4), atol=1e-12)

        R_vals = qutip.correlation_matrix_quadrature(a1, a2, rho=vac)
        V_from_vals = qutip.wigner_covariance_matrix(R=R_vals)
        np.testing.assert_allclose(V_from_vals, 0.5 * np.eye(4), atol=1e-12)

    def test_invalid_arguments_raise(self):
        a = qutip.destroy(4)
        with pytest.raises(ValueError):
            qutip.wigner_covariance_matrix(a1=a, a2=a)
        with pytest.raises(ValueError):
            qutip.wigner_covariance_matrix()
