cimport cython
from cython cimport double, complex
cimport numpy as np
import numpy as np
from libc.math cimport exp, fabs, fma, isfinite, pi, sqrt
cdef extern from "<complex>" namespace "std" nogil:
    double complex cexp "exp" (double complex x)


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef np.ndarray psi_fock_multiple_position_complex(int n_max, double complex[::1] x):

    """
    Compute the Fock-state wavefunctions psi_0 ... psi_{n_max} at complex
    positions x using an adapted recurrence relation.

    Parameters
    ----------
    n_max : int
        Highest Fock state number.
    x : np.ndarray[np.complex128_t]
        C-contiguous position(s) at which to evaluate the wavefunctions.

    Returns
    -------
    np.ndarray[np.complex128_t]
        Array of shape ``(n_max + 1, len(x))`` whose row ``n`` is psi_n(x).

    Examples
    --------
    ```python
    >>> psi_fock_multiple_position_complex(1, np.array([1.0 + 1.0j, 2.0 + 2.0j]))
    array([[ 0.40583486-0.63205035j, -0.49096842+0.56845369j],
           [ 1.46779135-0.31991701j, -2.99649822+0.21916143j]])
    >>> psi_fock_multiple_position_complex(61, np.array([1.0 + 1.0j, 2.0 + 2.0j]))[-1]
    array([-7.56548941e+03+9.21498621e+02j, -1.64189542e+08-3.70892077e+08j])
    ```

    References
    ----------
    - Pérez-Jordá, J. M. (2017). On the recursive solution of the quantum harmonic oscillator. *European Journal of Physics*, 39(1), 
      015402. doi:10.1088/1361-6404/aa9584
    """

    cdef Py_ssize_t start = 0, j, x_size = x.shape[0]
    cdef double complex[:, ::1] result = np.zeros(
        (n_max + 1, x_size), dtype=np.complex128
    )
    cdef double pi_025 = pi ** (-0.25)

    # Keep ordinary positions in contiguous runs. Switch before the
    # Gaussian becomes subnormal (near |x| = 37.6 in double precision).
    for j in range(x_size):
        if x[j].imag == 0 and fabs(x[j].real) > 37 and isfinite(x[j].real):
            if start < j:
                _advance_fock_rows(n_max, x, result, start, j)
            _scaled_fock_column(x[j].real, pi_025, result[:, j])
            start = j + 1
        else:
            result[0, j] = pi_025 * cexp(-(x[j] * x[j]) / 2)
    if start < x_size:
        _advance_fock_rows(n_max, x, result, start, x_size)
    return np.asarray(result)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _advance_fock_rows(int n_max, double complex[::1] x,
                             double complex[:, ::1] result,
                             Py_ssize_t start, Py_ssize_t stop):
    """Advance the ordinary recurrence for a run of positions."""
    cdef double complex temp1, temp2
    cdef int i
    cdef Py_ssize_t k
    for i in range(n_max):
        temp1 = sqrt(2.0 * (i + 1))
        temp2 = sqrt(i / (i + 1.0))
        if i == 0:
            for k in range(start, stop):
                result[i + 1, k] = 2 * x[k] * (result[i, k] / temp1)
        else:
            for k in range(start, stop):
                result[i + 1, k] = (2 * x[k] * (result[i, k] / temp1)
                                    - temp2 * result[i - 1, k])


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void _scaled_fock_column(double x, double pi_025, double complex[:] out):
    """Delay factors of exp(-400) until the recurrence can absorb them."""
    cdef Py_ssize_t n
    cdef int pending
    cdef double step = 400.0
    cdef double factor = exp(-step)
    cdef double previous = 0.0, current

    # Mehler's formula at t=1/2 gives |psi_n|^2 <= 2^n exp(-x^2/3).
    # If this bound is below exp(-1500) for all rows, they round to
    # zero. Test before squaring x or converting to an integer.
    if fabs(x) > sqrt(3.0 * (out.shape[0] + 1500.0)):
        return

    pending = <int>(0.5 * x * x / step)
    current = pi_025 * exp(fma(-0.5 * x, x, step * pending))
    for n in range(out.shape[0]):
        if pending and fabs(current) > 1.0:
            previous *= factor
            current *= factor
            pending -= 1

        # With factors pending, |current| <= 1. Two factors already
        # round to zero, but keep the unrounded pair for the next row.
        if pending == 0:
            out[n] = current
        elif pending == 1:
            out[n] = current * factor
        previous, current = current, (
            2 * x * (current / sqrt(2.0 * (n + 1)))
            - sqrt(n / (n + 1.0)) * previous
        )
