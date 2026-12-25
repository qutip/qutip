"""
This module contains specialized operators and channels for quantum optics.
"""
from __future__ import annotations

__all__ = ["beam_splitter", "lossy_thermal_kraus"]

import math
import numpy as np

from .qobj import Qobj
from .operators import destroy, qdiags, qeye
from ..typing import LayerType


def beam_splitter(
    a1: Qobj,
    a2: Qobj,
    phi: float = 0.0,
    theta: float = np.pi / 2,
    psi: float = 0.0,
) -> Qobj:
    """Lossless two-mode beam splitter unitary operator.

    Uses the SU(2) Euler parameterization from R. Campos, B. Saleh, and
    M. Teich, *Phys. Rev. A* **40**, 1371 (1989):

    .. math::

        B(\\phi, \\theta, \\psi) =
        e^{-i \\phi L_3} e^{-i \\theta L_2} e^{-i \\psi L_1}

    where

    .. math::

        L_1 = \\frac{1}{2}(a_1^\\dagger a_2 + a_2^\\dagger a_1), \\quad
        L_2 = \\frac{1}{2i}(a_1^\\dagger a_2 - a_2^\\dagger a_1), \\quad
        L_3 = \\frac{1}{2}(a_1^\\dagger a_1 - a_2^\\dagger a_2).

    Parameters
    ----------
    a1 : :class:`.Qobj`
        Annihilation operator for mode 1.

    a2 : :class:`.Qobj`
        Annihilation operator for mode 2.

    phi : float, default: 0.0
        Phase angle for the ``L3`` rotation.

    theta : float, default: pi/2
        Mixing angle for the ``L2`` rotation (``pi/2`` gives a 50:50 beam
        splitter).

    psi : float, default: 0.0
        Phase angle for the ``L1`` rotation.

    Returns
    -------
    oper : :class:`.Qobj`
        Beam splitter unitary operator.
    """
    L1 = 0.5 * (a1.dag() @ a2 + a2.dag() @ a1)
    L2 = -0.5j * (a1.dag() @ a2 - a2.dag() @ a1)
    L3 = 0.5 * (a1.dag() @ a1 - a2.dag() @ a2)
    out = (-1j * phi * L3).expm() @ (-1j * theta * L2).expm() @ (-1j * psi * L1).expm()
    out._isunitary = True
    return out


def lossy_thermal_kraus(
    N: int,
    eta: float,
    n_th: float = 0.0,
    *,
    dtype: LayerType = None,
) -> list[Qobj]:
    """Kraus operators for a single-mode bosonic lossy thermal channel.

    Implements the Kraus representation from C. Gagatsos et al.,
    *Phys. Rev. A* **96**, 062306 (2017):

    .. math::

        K_{k, l} = B_k A_l, \\quad k, l = 0, \\dots, N - 1,

    with :math:`G = 1 + (1 - \\eta) n_{\\mathrm{th}}` and
    :math:`\\tau = \\eta / G`.

    Parameters
    ----------
    N : int
        Hilbert space dimension (Fock cutoff).

    eta : float
        Channel transmissivity in ``[0, 1]`` (loss is ``1 - eta``).

    n_th : float, default: 0.0
        Mean thermal photon number of the environment (``>= 0``).

    dtype : type or str, optional
        Storage representation. Any data-layer known to ``qutip.data.to`` is
        accepted.

    Returns
    -------
    kraus_ops : list of :class:`.Qobj`
        Non-zero Kraus operators ``K_{k, l} = B_k @ A_l`` ordered with outer
        thermal-creation index ``k`` and inner loss index ``l``.
    """
    if not (0.0 <= eta <= 1.0):
        raise ValueError("Transmissivity eta must be in [0, 1].")
    if n_th < 0.0:
        raise ValueError("Thermal photon number n_th must be non-negative.")

    G = 1.0 + (1.0 - eta) * n_th
    tau = eta / G
    a = destroy(N, dtype=dtype)
    diag_A = qdiags([tau ** (0.5 * m) for m in range(N)], 0, dtype=dtype)
    a_pow = qeye(N, dtype=dtype)
    A_ops = []
    for l in range(N):
        coeff = np.sqrt(((1.0 - tau) ** l) / math.factorial(l))
        if coeff != 0.0:
            A_ops.append(coeff * (diag_A @ a_pow))
        a_pow = a_pow @ a

    if n_th == 0.0 or eta == 1.0:
        B_ops = [qeye(N, dtype=dtype)]
    else:
        diag_B = qdiags([G ** (-0.5 * m) for m in range(N)], 0, dtype=dtype)
        adag = a.dag()
        adag_pow = qeye(N, dtype=dtype)
        B_ops = []
        for k in range(N):
            coeff = np.sqrt((((G - 1.0) / G) ** k) / (G * math.factorial(k)))
            if coeff != 0.0:
                B_ops.append(coeff * (adag_pow @ diag_B))
            adag_pow = adag_pow @ adag

    return [B @ A for B in B_ops for A in A_ops]
