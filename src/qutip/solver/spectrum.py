__all__ = ['spectrum', 'spectrum_correlation_fft']

import functools

import numpy as np
import scipy.fftpack

from .steadystate import steadystate
from ..core import liouvillian, lindblad_dissipator, spre, expect
from ..core import data as _data
from qutip.settings import settings

def spectrum(H, wlist, c_ops, a_op, b_op, solver="es"):
    r"""
    Calculate the spectrum of the correlation function
    :math:`\lim_{t \to \infty} \left<A(t+\tau)B(t)\right>`,
    i.e., the Fourier transform of the correlation function:

    .. math::

        S(\omega) = \int_{-\infty}^{\infty}
        \lim_{t \to \infty} \left<A(t+\tau)B(t)\right>
        e^{-i\omega\tau} d\tau.

    using the solver indicated by the ``solver`` parameter. Note: this spectrum
    is only defined for stationary statistics (uses steady state rho0)

    Parameters
    ----------
    H : :class:`.qobj`
        system Hamiltonian.
    wlist : array_like
        List of frequencies for :math:`\omega`.
    c_ops : list
        List of collapse operators.
    a_op : :class:`.Qobj`
        Operator A.
    b_op : :class:`.Qobj`
        Operator B.
    solver : str, {'es', 'pi', 'solve'}, default: 'es'
        Choice of solver, ``es`` for exponential series and
        ``pi`` for psuedo-inverse, ``solve`` for generic solver.

    Returns
    -------
    spectrum : array
        An array with spectrum :math:`S(\omega)` for the frequencies
        specified in `wlist`. It is real when ``a_op == b_op.dag()``, and
        complex otherwise.

    """
    if not H.issuper:
        L = liouvillian(H, c_ops)
    else:
        L = H + sum([lindblad_dissipator(c) for c in c_ops])
    if solver == "es":
        half_spectrum = _spectrum_es
    elif solver in ["pi", "solve"]:
        half_spectrum = functools.partial(_spectrum_pi,
                                          use_pinv=solver == "pi")
    else:
        raise ValueError(
            f"Unrecognized choice of solver {solver} "
            "(use 'es', 'pi' or 'solve')."
        )
    # The solvers integrate over tau > 0. For a Liouvillian that preserves
    # Hermiticity, the tau < 0 half of the integral is the complex conjugate of
    # the same quantity for b_op.dag() and a_op.dag().
    positive = half_spectrum(L, wlist, a_op, b_op)
    if a_op == b_op.dag():
        return 2 * positive.real
    return positive + half_spectrum(L, wlist, b_op.dag(), a_op.dag()).conj()


def spectrum_correlation_fft(tlist, y, inverse=False):
    """
    Calculate the power spectrum corresponding to a two-time correlation
    function using FFT.

    Parameters
    ----------
    tlist : array_like
        List of times at which the correlation function is evaluated.
        Can be a single-sided array starting from 0 (e.g., [0, T]) or a
        symmetric array centered at zero (e.g., [-T, T]). Single-sided
        arrays are automatically mirrored to form symmetric array
    y : array_like
        list/array of correlations corresponding to time delays :math:`t`.
    inverse: bool, default: False
        boolean parameter for using a positive exponent in the Fourier
        Transform instead. Default is False.

    Returns
    -------
    w, S : tuple
        Returns an array of angular frequencies 'w' and the corresponding
        two-sided power spectrum 'S(w)'.

    """
    tlist = np.asarray(tlist)
    dt = tlist[1] - tlist[0]
    # check if 0 is present in tlist
    if not np.any(np.isclose(tlist, 0, atol=dt / 2)):
        raise ValueError("tlist must contain zero")
    # constructing negative values to maintain symmetry of the FFT
    if np.any(tlist < 0):
        # check if lengths match and values are symmetric
        if not np.allclose(tlist, -tlist[::-1]):
            raise ValueError("tlist must be symmetric around zero")
        final_tlist = tlist
        final_y = y
        total_N = len(final_tlist)
    else:
        # combining to make it suitable
        # for evaluation on two sided interval as demanded by FFT
        neg_tlist = -tlist[1:][::-1]
        neg_y = np.conj(y[1:][::-1])
        final_tlist = np.hstack((neg_tlist, tlist))
        final_y = np.hstack((neg_y, y))
        total_N = len(final_tlist)
    if not np.allclose(np.diff(final_tlist), dt):
        raise ValueError('tlist must be equally spaced for FFT.')
    final_y = np.fft.ifftshift(final_y)
    if inverse:
        F = total_N * scipy.fftpack.ifft(final_y)
    else:
        F = scipy.fftpack.fft(final_y)
    # calculate the frequencies for the components in F
    f = scipy.fftpack.fftfreq(total_N, dt)
    # re-order frequencies from most negative to most positive (centre on 0)
    idx = np.argsort(f)
    return 2 * np.pi * f[idx], dt * np.real(F[idx])


def _spectrum_es(L, wlist, a_op, b_op):
    r"""
    Internal function for calculating the spectrum of the correlation function
    :math:`\left<A(\tau)B(0)\right>`, integrated over :math:`\tau > 0` only.
    """
    # find the steady state density matrix and a_op and b_op expecation values
    rho0 = steadystate(L)
    a_op_ss = expect(a_op, rho0)
    b_op_ss = expect(b_op, rho0)
    # eseries solution for (b * rho0)(t)
    states, rates = _diagonal_evolution(L, b_op * rho0)
    # correlation
    ampls = [_data.expect(a_op.data, state) for state in states]
    # make covariance
    ampls += [-a_op_ss * b_op_ss]
    rates += [0]
    # Tidy up similar rates.
    order = np.argsort(rates)
    clean_rates = []
    clean_ampls = []
    prev_rate = np.nan
    for idx in order:
        if np.abs(rates[idx] - prev_rate) < settings.core["atol"]:
            clean_ampls[-1] += ampls[idx]
        else:
            clean_rates.append(rates[idx])
            clean_ampls.append(ampls[idx])
            prev_rate = rates[idx]
    # Remove 0 amplitude
    rates, ampls = np.array(clean_rates), np.array(clean_ampls)
    keep = np.abs(ampls) > settings.core["atol"]
    rates, ampls = rates[keep], ampls[keep]
    LW = np.subtract.outer(1j * np.array(wlist), rates).T
    return ampls @ (1 / LW)


#
# pseudo-inverse solvers
def _spectrum_pi(L, wlist, a_op, b_op, use_pinv=False):
    r"""
    Internal function for calculating the spectrum of the correlation function
    :math:`\left<A(\tau)B(0)\right>`, integrated over :math:`\tau > 0` only.
    """
    dtype = type(L.data)
    rho_ss = steadystate(L)
    tr_mat = _data.identity[dtype](rho_ss.shape[0])
    tr_vec = _data.column_stack(tr_mat).transpose()
    rho = _data.column_stack(rho_ss.data)

    A = L.data
    ket = spre(b_op).data @ rho
    bra = tr_vec @ spre(a_op).data

    I = _data.identity[dtype](L.shape[0])
    P = _data.kron(rho, tr_vec)
    Q = I - P
    # Remove the stationary part of ket. Its contribution grows as 1/w and
    # only cancels up to rounding errors, so it ruins results close to w = 0.
    ket = Q @ ket

    spectrum = np.zeros(len(wlist), dtype=complex)
    for idx, w in enumerate(wlist):
        if use_pinv and np.abs(w) > settings.core["atol"]:
            # At w == 0., "L - iw" is singular
            MMR = _data.inv(-1.0j * w * I + A)
        else:
            MMR = Q @ _data.solve(-1.0j * w * I + A, Q)

        spectrum[idx] = -_data.inner_op(bra, MMR, ket)
    return spectrum


def _diagonal_evolution(L, rho0, sparse=False):
    if rho0.norm() < settings.core["atol"]:
        return [_data.zeros["CSR"](*rho0.shape)], [0]
    if isinstance(L.data, _data.CSR) and not sparse:
        L = L.to(_data.Dense)
    evals, evecs = _data.eigs(L.data)
    size = rho0.shape[0] * rho0.shape[1]
    r0 = _data.column_stack(rho0.data)
    v0 = _data.solve(evecs, r0)
    vv = evecs @ _data.diag(v0.to_array().flatten(), [0])
    states = []
    rates = []
    for ket, rate in zip(_data.split_columns(vv), evals):
        if _data.norm.l2(ket) < settings.core["atol"]:
            continue
        states.append(_data.column_unstack(ket, rho0.shape[0]))
        rates.append(rate)
    return states, rates
