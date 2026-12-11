from types import SimpleNamespace

import numpy as np
import pytest

from qutip.solver.multitrajresult import MultiTrajResult


@pytest.mark.parametrize("mean", [-0.1, -0.05, 0.0, 0.05])
def test_target_tolerance_is_symmetric_in_mean(mean):
    # gh-3154: the relative term must use |mean|. With the signed mean the
    # target vanishes at mean = -atol / rtol, so the estimated number of
    # trajectories diverges and the run never stops.
    result = SimpleNamespace(
        num_trajectories=1000,
        _target_ntraj=60000,
        _target_tols=[(0.005, 0.05)],
        stats={},
        _deterministic_weight_info=[],
        _estimated_ntraj=None,
        _average_computer=lambda: (np.array([mean]), np.array([0.02])),
    )
    estimate = MultiTrajResult._target_tolerance_end(result)
    assert np.isfinite(estimate)
    assert estimate <= 0
    assert result.stats["end_condition"] == "target tolerance reached"
