import numpy as np
from scipy.special import factorial, hermite
from qutip import basis, coherent, tensor, rand_dm
import pytest
from qutip.distributions import (
    TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction,
    HarmonicOscillatorProbabilityFunction
)

# Fixtures provide reusable test data for the test functions below.

@pytest.fixture
def harmonic_oscillator_ground_state():
    """
    Fixture for the ground state wavefunction of a harmonic oscillator.
    
    Returns:
        np.ndarray: Ground state wavefunction as a 2D complex array.
    """
    return basis(1,0)

@pytest.fixture
def harmonic_oscillator_first_excited_state():
    """
    Fixture for the first excited state wavefunction of a harmonic oscillator.
    
    Returns:
        np.ndarray: First excited state wavefunction as a 2D complex array.
    """
    return basis(2,1)

@pytest.fixture
def two_mode_wavefunction():
    """
    Fixture for the wavefunction of a two-mode quantum system.
    
    Returns:
        Qobj: Tensor product of the ground states for two modes.
    """
    psi1 = basis(5, 0)  # Ground state for mode 1
    psi2 = basis(5, 0)  # Ground state for mode 2
    return tensor(psi1, psi2)

@pytest.fixture
def two_mode_density_matrix(two_mode_wavefunction):
    """
    Fixture for the density matrix of a two-mode quantum system.
    
    Args:
        two_mode_wavefunction (Qobj): Wavefunction of the two-mode system.

    Returns:
        Qobj: Density matrix for the two-mode system.
    """
    return two_mode_wavefunction.proj()

@pytest.fixture
def density_matrix():
    """
    Fixture for the density matrix of a single-mode quantum system.
    
    Returns:
        Qobj: Density matrix for the ground state.
    """
    psi = basis(5, 0)  # Ground state
    return psi.proj()

# Tests for initializing the harmonic oscillator wavefunction.

def test_harmonic_oscillator_initialization():
    """
    Tests the initialization of the Harmonic Oscillator WaveFunction object.
    """
    wavefunc = HarmonicOscillatorWaveFunction()
    assert wavefunc.xlabels == [r'$x$']
    assert wavefunc.omega == 1.0
    assert len(wavefunc.xvecs) == 1
    assert wavefunc.xvecs[0].shape == (250,)

# Tests for ground state properties of the harmonic oscillator wavefunction.

def test_harmonic_oscillator_wavefunction_ground_state(harmonic_oscillator_ground_state):
    """
    Validates properties of the harmonic oscillator's ground state wavefunction.

    Args:
        harmonic_oscillator_ground_state (np.ndarray): Ground state wavefunction.
    """
    wavefunc = HarmonicOscillatorWaveFunction()
    wavefunc.update(harmonic_oscillator_ground_state)

    assert wavefunc.data is not None
    assert wavefunc.data.shape == (250,)
    assert np.all(np.isfinite(wavefunc.data))  
    assert np.allclose(wavefunc.data.imag, 0.0, atol=1e-10)
    assert np.allclose(wavefunc.data, wavefunc.data[::-1], atol=1e-10)

# Tests for the first excited state properties.

def test_harmonic_oscillator_wavefunction_first_excited_state(harmonic_oscillator_first_excited_state):
    """
    Validates properties of the harmonic oscillator's first excited state.

    Args:
        harmonic_oscillator_first_excited_state (np.ndarray): First excited state wavefunction.
    """
    wavefunc = HarmonicOscillatorWaveFunction()
    wavefunc.update(harmonic_oscillator_first_excited_state)

    assert wavefunc.data.shape == (250,)
    assert np.all(np.isfinite(wavefunc.data))
    assert np.allclose(wavefunc.data.imag, 0.0, atol=1e-10) 

    # Symmetry check: odd function property of the first excited state
    midpoint = len(wavefunc.data) // 2
    if len(wavefunc.data) % 2 == 0:
        left = wavefunc.data[:midpoint]
        right = wavefunc.data[midpoint:][::-1]
    else:
        left = wavefunc.data[:midpoint]
        right = wavefunc.data[midpoint + 1:][::-1]

    assert np.allclose(left, -right, atol=1e-10)

# Tests with custom spatial extents.

def test_harmonic_oscillator_with_custom_extent(harmonic_oscillator_ground_state):
    """
    Tests wavefunction initialization with custom spatial extent and steps.

    Args:
        harmonic_oscillator_ground_state (np.ndarray): Ground state wavefunction.
    """
    extent = [-10, 10]
    steps = 500
    wavefunc = HarmonicOscillatorWaveFunction(extent=extent, steps=steps)
    wavefunc.update(harmonic_oscillator_ground_state)

    assert wavefunc.xvecs[0][0] == extent[0]
    assert wavefunc.xvecs[0][-1] == extent[1]
    assert wavefunc.xvecs[0].shape == (steps,)

# Test the wavefunction for a highly excited state of the harmonic oscillator.

def test_harmonic_oscillator_high_excited_state():
    """
    Tests the wavefunction for a highly excited harmonic oscillator state.

    Ensures the wavefunction has the correct shape and contains valid finite values.
    """
    high_state = np.zeros((1, 50), dtype=complex)
    high_state[0, -1] = 1.0 + 0.0j

    wavefunc = HarmonicOscillatorWaveFunction()
    wavefunc.update(high_state)

    assert wavefunc.data.shape == (250,)
    assert np.all(np.isfinite(wavefunc.data))


@pytest.mark.parametrize("n, x, expected", [
    (750, 38.5, 0.36707187144452167),  # subnormal ground state
    (801, 39.0, 0.18459377851348404),  # ground state rounds to zero
    (1500, 50.0, -0.08418853722530552),
    (5000, 100.0, 0.21204580331143086),
])
def test_high_fock_wavefunction_near_turning_point(n, x, expected):
    # Evaluated with 80 decimal digits using mpmath.hermite(n, x) times
    # exp(-x**2 / 2) / sqrt(sqrt(pi) * 2**n * n!).
    state = basis(n + 1, n)
    wave = HarmonicOscillatorWaveFunction(state, extent=[-x, x], steps=2)
    np.testing.assert_allclose(
        wave.data, [(-1)**n * expected, expected], rtol=1e-11, atol=0
    )


def test_high_fock_probability():
    state = basis(802, 801)
    prob = HarmonicOscillatorProbabilityFunction(
        state, extent=[-39, 39], steps=2
    )
    np.testing.assert_allclose(prob.data, 0.18459377851348404**2, rtol=1e-11)


def test_fock_rows_mixed_positions():
    from qutip._distributions import psi_fock_multiple_position_complex

    positions = np.array([1 + 1j, -39, 0, 40, 1e250], dtype=complex)
    rows = psi_fock_multiple_position_complex(100, positions)
    np.testing.assert_allclose(rows[0, 0], np.pi**-0.25 * np.exp(-1j))
    np.testing.assert_allclose(rows[0, 2], np.pi**-0.25)
    # A recoverable tail while the ground state is zero (mpmath, 80 dps).
    np.testing.assert_allclose(rows[100, 1], 1.0884861679816088e-236,
                               rtol=1e-12, atol=0)
    np.testing.assert_allclose(rows[41, 3], 2.635097687147879e-301,
                               rtol=1e-12, atol=0)
    np.testing.assert_array_equal(rows[:, 4], 0)


def test_large_coherent_state_position_wavefunction():
    # Both the vacuum coefficient and the ground-state wavefunction at
    # the packet center round to zero. The displaced Gaussian does not.
    alpha = 40.0
    ket = coherent(2500, alpha, method="analytic")
    center = np.sqrt(2) * alpha
    wave = HarmonicOscillatorWaveFunction(
        ket, extent=[center - 1, center + 1], steps=3
    )
    expected = np.pi**(-0.25) * np.exp(-0.5 * (wave.xvecs[0] - center)**2)
    np.testing.assert_allclose(wave.data, expected, rtol=1e-11, atol=0)


# Tests for normalization of wavefunctions.

def test_harmonic_oscillator_wavefunction_normalization(harmonic_oscillator_ground_state):
    """
    Tests the normalization of a harmonic oscillator wavefunction.

    Args:
        harmonic_oscillator_ground_state (np.ndarray): Ground state wavefunction.
    """
    wavefunc = HarmonicOscillatorWaveFunction()
    wavefunc.update(harmonic_oscillator_ground_state)

    dx = wavefunc.xvecs[0][1] - wavefunc.xvecs[0][0]
    integral = np.sum(np.abs(wavefunc.data) ** 2) * dx

    assert np.isclose(integral, 1.0, atol=1e-2)

# Tests for probability functions.

def test_harmonic_oscillator_probability_function_update(density_matrix):
    """
    Validates the update of a harmonic oscillator's probability function.

    Args:
        density_matrix (Qobj): Density matrix of the quantum system.
    """
    prob_func = HarmonicOscillatorProbabilityFunction()
    prob_func.update(density_matrix)
    assert len(prob_func.xvecs) == 1
    assert prob_func.data.shape == (250,)  
    assert prob_func.data.min() >= 0  
    assert np.isclose(prob_func.data.sum() * (prob_func.xvecs[0][1] - prob_func.xvecs[0][0]), 1.0, atol=1e-2) 

# Tests for two-mode quantum system properties.

def test_two_mode_quadrature_correlation_update(two_mode_wavefunction):
    """
    Validates the update of the two-mode quadrature correlation.

    Args:
        two_mode_wavefunction (Qobj): Wavefunction of the two-mode system.
    """
    corr = TwoModeQuadratureCorrelation()
    corr.update(two_mode_wavefunction)

    assert corr.data.shape == (250, 250)
    assert corr.data.min() >= 0

    dx1 = corr.xvecs[0][1] - corr.xvecs[0][0]
    dx2 = corr.xvecs[1][1] - corr.xvecs[1][0]
    integral = corr.data.sum() * dx1 * dx2
    assert np.isclose(integral, 1.0, atol=1e-2)


def test_two_mode_quadrature_correlation_matches_direct():
    N, theta1, theta2 = 3, 0.3, -0.7
    rho = rand_dm([N, N], seed=3)
    corr = TwoModeQuadratureCorrelation(rho, theta1, theta2, steps=21)
    X1, X2 = np.meshgrid(*corr.xvecs)

    def a(n, x, theta):
        return (np.exp(-1j * theta * n - x ** 2 / 2) * hermite(n)(x)
                / np.sqrt(np.sqrt(np.pi) * 2 ** n * factorial(n)))

    expected = sum(
        rho.full()[n1 * N + n2, p1 * N + p2]
        * a(n1, X1, theta1) * a(p1, X1, theta1).conj()
        * a(n2, X2, theta2) * a(p2, X2, theta2).conj()
        for n1 in range(N) for n2 in range(N)
        for p1 in range(N) for p2 in range(N)
    )
    np.testing.assert_allclose(corr.data, expected, atol=1e-12)
