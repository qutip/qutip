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


# For all the matrices below, element [m, n] is built from the operator
# product basis[n] * basis[m].

def _two_mode_operators(N):
    a1 = qutip.tensor(qutip.destroy(N), qutip.qeye(N))
    a2 = qutip.tensor(qutip.qeye(N), qutip.destroy(N))
    return a1, a2


def _quadratures(a, g):
    return (a + a.dag()) / g, -1j * (a - a.dag()) / g


class TestCorrelationMatrix:
    def test_operator_order(self):
        a = qutip.destroy(5)
        basis = [a, a.dag()]
        ops = qutip.correlation_matrix(basis)
        assert ops.shape == (2, 2)
        for m in range(2):
            for n in range(2):
                assert ops[m, n] == basis[n] * basis[m]

    def test_expectation_values(self):
        a = qutip.destroy(5)
        C = qutip.correlation_matrix([a, a.dag()], qutip.basis(5, 1))
        # <a.dag() a> = 1 and <a a.dag()> = 2 for the Fock state |1>
        np.testing.assert_allclose(C, [[0, 1], [2, 0]], atol=1e-12)

    def test_field(self):
        a1, a2 = _two_mode_operators(4)
        vacuum = qutip.tensor(qutip.basis(4, 0), qutip.basis(4, 0))
        C = qutip.correlation_matrix_field(a1, a2, rho=vacuum)
        expected = np.zeros((4, 4))
        expected[1, 0] = expected[3, 2] = 1
        np.testing.assert_allclose(C, expected, atol=1e-12)

    @pytest.mark.parametrize("g", [np.sqrt(2), 1, 2])
    def test_quadrature(self, g):
        a1, a2 = _two_mode_operators(4)
        vacuum = qutip.tensor(qutip.basis(4, 0), qutip.basis(4, 0))
        C = qutip.correlation_matrix_quadrature(a1, a2, rho=vacuum, g=g)
        block = np.array([[1, -1j], [1j, 1]]) / g**2
        expected = np.kron(np.eye(2), block)
        np.testing.assert_allclose(C, expected, atol=1e-12)


class TestCovarianceMatrix:
    @pytest.mark.parametrize("symmetrized, off_diagonal",
                             [(True, 0), (False, 0.5j)])
    def test_coherent_state(self, symmetrized, off_diagonal):
        # A non-zero amplitude checks that the means are subtracted.
        x, p = _quadratures(qutip.destroy(20), np.sqrt(2))
        rho = qutip.coherent_dm(20, 0.4 - 0.2j)
        V = qutip.covariance_matrix([x, p], rho, symmetrized=symmetrized)
        expected = [[0.5, -off_diagonal], [off_diagonal, 0.5]]
        np.testing.assert_allclose(V, expected, atol=1e-10)


class TestWignerCovarianceMatrix:
    @pytest.mark.parametrize("g", [np.sqrt(2), 1, 2])
    def test_vacuum_from_all_inputs(self, g):
        a1, a2 = _two_mode_operators(4)
        vacuum = qutip.tensor(qutip.basis(4, 0), qutip.basis(4, 0))
        expected = np.eye(4) / g**2

        from_fields = qutip.wigner_covariance_matrix(a1, a2, rho=vacuum, g=g)
        R_ops = qutip.correlation_matrix_quadrature(a1, a2, g=g)
        from_operators = qutip.wigner_covariance_matrix(R=R_ops, rho=vacuum)
        R_values = qutip.correlation_matrix_quadrature(
            a1, a2, rho=vacuum, g=g
        )
        from_values = qutip.wigner_covariance_matrix(R=R_values)

        for V in [from_fields, from_operators, from_values]:
            np.testing.assert_allclose(V, expected, atol=1e-12)

    def test_missing_input(self):
        a1, a2 = _two_mode_operators(4)
        with pytest.raises(ValueError, match="Must give rho"):
            qutip.wigner_covariance_matrix(a1, a2)
        with pytest.raises(ValueError, match="Must give either"):
            qutip.wigner_covariance_matrix()
