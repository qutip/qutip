import gc
import weakref

import numpy as np
import pytest

import qutip
from qutip.solver.result import Result
from qutip.solver.multitrajresult import MultiTrajResult, McResult, NmmcResult


def fill_options(**kwargs):
    return {
        "store_states": None,
        "store_final_state": False,
        "keep_runs_results": False,
        **kwargs
    }


def e_op_state_by_time(t, state):
    """ An e_ops function that returns the state multiplied by the time. """
    return t * state


class TestResult:
    @pytest.mark.parametrize(["N", "e_ops", "options"], [
        pytest.param(10, (), {}, id="no-e-ops"),
        pytest.param(
            10, qutip.create(10), {"store_states": True}, id="store-states",
        )
    ])
    def test_states(self, N, e_ops, options):
        res = Result(e_ops, fill_options(**options))
        for i in range(N):
            res.add(i, qutip.basis(N, i))
        np.testing.assert_allclose(np.array(res.times), np.arange(N))
        assert res.states == [qutip.basis(N, i) for i in range(N)]
        assert res.final_state == qutip.basis(N, N-1)

    @pytest.mark.parametrize(["N", "e_ops", "options"], [
        pytest.param(10, (), {
            "store_states": False, "store_final_state": True
        }, id="no-e-ops"),
        pytest.param(10, qutip.create(10), {
            "store_final_state": True,
        }, id="with-eops"),
    ])
    def test_final_state_only(self, N, e_ops, options):
        res = Result(e_ops, fill_options(**options))
        for i in range(N):
            res.add(i, qutip.basis(N, i))
        np.testing.assert_allclose(np.array(res.times), np.arange(N))
        assert res.states == []
        assert res.final_state == qutip.basis(N, N-1)

    @pytest.mark.parametrize(["N", "e_ops", "results"], [
        pytest.param(
            10, qutip.num(10), {0: np.arange(10)}, id="single-e-op",
        ),
        pytest.param(
            10,
            [qutip.num(10), qutip.qeye(10)],
            {0: np.arange(10), 1: np.ones(10)},
            id="list-e-ops",
        ),
        pytest.param(
            10,
            {"a": qutip.num(10), "b": qutip.qeye(10)},
            {"a": np.arange(10), "b": np.ones(10)},
            id="dict-e-ops",
        ),
        pytest.param(
            5, qutip.QobjEvo(qutip.num(5)), {0: np.arange(5)}, id="qobjevo",
        ),
        pytest.param(
            5, e_op_state_by_time,
            {0: [i * qutip.basis(5, i) for i in range(5)]},
            id="function",
        )
    ])
    def test_expect_and_e_ops(self, N, e_ops, results):
        res = Result(
            e_ops,
            fill_options(
                store_final_state=False,
                store_states=False),
        )
        if isinstance(e_ops, dict):
            raw_ops = e_ops
        elif isinstance(e_ops, (list, tuple)):
            raw_ops = dict(enumerate(e_ops))
        else:
            raw_ops = {0: e_ops}
        for i in range(N):
            res.add(i, qutip.basis(N, i))
        np.testing.assert_allclose(np.array(res.times), np.arange(N))
        assert res.final_state is None
        assert not res.states
        for i, k in enumerate(results):
            assert res.e_ops[k].op is raw_ops[k]
            e_op_call_values = [
                res.e_ops[k](i, qutip.basis(N, i)) for i in range(N)
            ]
            if isinstance(res.expect[i][0], qutip.Qobj):
                assert (res.expect[i] == results[k]).all()
                assert res.e_data[k] == results[k]
                assert e_op_call_values == results[k]
            else:
                np.testing.assert_allclose(res.expect[i], results[k])
                np.testing.assert_allclose(res.e_data[k], results[k])
                np.testing.assert_allclose(e_op_call_values, results[k])

    def test_add_processor(self):
        res = Result([], fill_options(store_states=False, method="vern7"))
        a = []
        b = []
        states = [{"t": 0}, {"t": 1}]

        res.add_processor(lambda t, state: a.append((t, state)))
        res.add(0, states[0])
        res.add_processor(
            lambda t, state: b.append((t, state)),
            requires_copy=True,
        )
        res.add(1, states[1])

        assert a == [(0, {"t": 0}), (1, {"t": 1})]
        assert a[0][1] is states[0]  # no copy made
        assert a[1][1] is not states[1]  # copy made (for b)
        assert b == [(1, {"t": 1})]
        assert b[0][1] is not states[1]  # copy made

    def test_repr_minimal(self):
        res = Result(
            [],
            fill_options(store_final_state=False, store_states=False),
        )
        assert repr(res) == "\n".join([
            "<Result",
            "  Solver: None",
            "  Number of e_ops: 0",
            "  State not saved.",
            ">",
        ])

    def test_repr_full(self):
        res = Result(
            [qutip.num(5), qutip.qeye(5)],
            fill_options(store_states=True),
            solver="test-solver",
            stats={"stat-a": 1, "stat-b": 2},
        )
        for i in range(5):
            res.add(i, qutip.basis(5, i))
        assert repr(res) == "\n".join([
            "<Result",
            "  Solver: test-solver",
            "  Solver stats:",
            "    stat-a: 1",
            "    stat-b: 2",
            "  Time interval: [0, 4] (5 steps)",
            "  Number of e_ops: 2",
            "  States saved.",
            ">",
        ])


def _num_test_system():
    return qutip.num(3), qutip.basis(3, 1), [0, 0.1, 0.2], [qutip.destroy(3)]


def _mesolve(**options):
    H, psi, tlist, c_ops = _num_test_system()
    return qutip.mesolve(H, psi, tlist, c_ops, options=options)


def _mcsolve(**kwargs):
    H, psi, tlist, c_ops = _num_test_system()
    return qutip.mcsolve(
        H, psi, tlist, c_ops, e_ops=[H], ntraj=3,
        options={"progress_bar": False, "map": "serial"}, **kwargs
    )


def _smesolve():
    H, psi, tlist, c_ops = _num_test_system()
    return qutip.smesolve(
        H, psi.proj(), tlist, sc_ops=c_ops, e_ops=[H], ntraj=2,
        options={
            "progress_bar": False, "map": "serial",
            "store_measurement": True,
        },
    )


@pytest.mark.parametrize("solve", [
    pytest.param(_mesolve, id="mesolve-states"),
    pytest.param(
        lambda: _mesolve(store_states=False, store_final_state=True),
        id="mesolve-final-state",
    ),
    pytest.param(_mcsolve, id="mcsolve"),
    pytest.param(lambda: _mcsolve(target_tol=0.5), id="mcsolve-target-tol"),
    pytest.param(_smesolve, id="smesolve-measurement"),
])
def test_result_does_not_form_reference_cycle(solve):
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        reference = weakref.ref(solve())
        assert reference() is None
    finally:
        if gc_was_enabled:
            gc.enable()
        gc.collect()


def e_op_num(t, state):
    """ An e_ops function that returns the ground state occupation. """
    return state.dag() @ qutip.num(5) @ state


class TestMultiTrajResult:
    @pytest.fixture(autouse=True)
    def _set_random_generator(self, random_generator):
        self.random_generator = random_generator

    def _fill_trajectories(self, multiresult, N, ntraj,
                           collapse=False, noise=0, dm=False,
                           include_no_jump=False, rel_weights=None):

        for k in range(ntraj + include_no_jump):
            # The fixed weight trajectory is not counted
            result = Result(multiresult._raw_ops, multiresult.options)
            result.collapse = []
            for t in range(N):
                delta = 1 + noise * self.random_generator.standard_normal()
                state = qutip.basis(N, t) * delta
                if dm:
                    state = state.proj()
                result.add(t, state)
                if collapse:
                    result.collapse.append((t+0.1, 0))
                    result.collapse.append((t+0.2, 1))
                    result.collapse.append((t+0.3, 1))

            if rel_weights is not None:
                result.trace = rel_weights[k]

            if include_no_jump and k == 0:
                multiresult.add_deterministic(result, 0.25)
            elif include_no_jump:
                if multiresult.add((0, result, 0.75)) <= 0:
                    break
            else:
                if multiresult.add((0, result, 1.)) <= 0:
                    break

    def _check_types(self, multiresult):
        assert isinstance(multiresult.std_expect, list)
        assert isinstance(multiresult.average_e_data, dict)
        assert isinstance(multiresult.std_expect, list)
        assert isinstance(multiresult.average_e_data, dict)
        assert isinstance(multiresult.runs_weights, list)
        assert isinstance(multiresult.deterministic_weights, list)

        if multiresult.trajectories:
            assert isinstance(multiresult.runs_expect, list)
            assert isinstance(multiresult.runs_e_data, dict)
        else:
            assert multiresult.runs_expect == []
            assert multiresult.runs_e_data == {}

    @pytest.mark.parametrize('keep_runs_results', [True, False])
    @pytest.mark.parametrize('dm', [True, False])
    @pytest.mark.parametrize('include_no_jump', [True, False])
    def test_McResult(self, dm, include_no_jump, keep_runs_results):
        N = 10
        ntraj = 5
        e_ops = [qutip.num(N), qutip.qeye(N)]
        opt = fill_options(keep_runs_results=keep_runs_results)

        m_res = McResult(e_ops, opt, stats={"num_collapse": 2})
        m_res.add_end_condition(ntraj, None)
        self._fill_trajectories(m_res, N, ntraj, collapse=True,
                                dm=dm, include_no_jump=include_no_jump)

        np.testing.assert_allclose(np.array(m_res.times), np.arange(N))
        assert m_res.stats['end_condition'] == "ntraj reached"
        self._check_types(m_res)

        assert np.all(np.array(m_res.col_which) < 2)
        assert isinstance(m_res.collapse, list)
        assert len(m_res.col_which[0]) == len(m_res.col_times[0])
        if include_no_jump and keep_runs_results:
            assert len(m_res.deterministic_trajectories) == 1

        expected = 0.75 * np.ones(N-1) if include_no_jump else np.ones(N-1)
        np.testing.assert_allclose(m_res.photocurrent[0], expected)
        np.testing.assert_allclose(m_res.photocurrent[1], 2 * expected)

    @pytest.mark.parametrize(['include_no_jump', 'martingale',
                              'result_trace'], [
        pytest.param(False, [[1.] * 10] * 5, [1.] * 10,
                     id='constant-martingale'),
        pytest.param(True, [[1.] * 10] * 6, [1.] * 10,
                     id='constant-marting-no-jump'),
        pytest.param(
            False,
            [[(j - 1) * np.sin(i) for i in range(10)] for j in range(5)],
            [np.sin(i) for i in range(10)],
            id='timedep-marting'
        ),
        pytest.param(
            True,
            [[(j - 1) * np.sin(i) for i in range(10)] for j in range(6)],
            [(-0.25 + 2.0 * 0.75) * np.sin(i) for i in range(10)],
            id='timedep-marting-no-jump'
        ),
    ])
    def test_NmmcResult(self, include_no_jump, martingale, result_trace):
        N = 10
        ntraj = 5
        m_res = NmmcResult([], fill_options(), stats={"num_collapse": 2})
        m_res.add_end_condition(ntraj, None)
        self._fill_trajectories(m_res, N, ntraj, collapse=True,
                                include_no_jump=include_no_jump,
                                rel_weights=martingale)

        np.testing.assert_allclose(np.array(m_res.times), np.arange(N))
        assert m_res.stats['end_condition'] == "ntraj reached"
        self._check_types(m_res)

        assert np.all(np.array(m_res.col_which) < 2)
        assert isinstance(m_res.collapse, list)
        assert len(m_res.col_which[0]) == len(m_res.col_times[0])

        np.testing.assert_almost_equal(m_res.average_trace, result_trace)
        for i, (s1, s2) in enumerate(zip(m_res.average_states, result_trace)):
            assert s1 == s2 * qutip.fock_dm(10, i)

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize('keep_runs_results', [True, False])
    @pytest.mark.parametrize('include_no_jump', [True, False])
    @pytest.mark.parametrize(["e_ops", "results"], [
        pytest.param(qutip.num(5), [np.arange(5)], id="single-e-op"),
        pytest.param(
            {"a": qutip.num(5), "b": qutip.qeye(5)},
            [np.arange(5), np.ones(5)],
            id="dict-e-ops",
        ),
        pytest.param(qutip.QobjEvo(qutip.num(5)), [np.arange(5)], id="qobjevo"),
        pytest.param(e_op_num, [np.arange(5)], id="function"),
        pytest.param(
            [qutip.num(5), e_op_num],
            [np.arange(5), np.arange(5)],
            id="list-e-ops",
        ),
    ])
    def test_multitraj_expect(self, keep_runs_results, include_no_jump,
                              e_ops, results):
        N = 5
        ntraj = 25
        opt = fill_options(
            keep_runs_results=keep_runs_results, store_final_state=True
        )
        m_res = MultiTrajResult(e_ops, opt, stats={})
        self._fill_trajectories(m_res, N, ntraj, noise=0.01,
                                include_no_jump=include_no_jump)

        for expect, expected in zip(m_res.average_expect, results):
            np.testing.assert_allclose(expect, expected,
                                       atol=1e-14, rtol=0.02)

        for variance, expected in zip(m_res.std_expect, results):
            np.testing.assert_allclose(variance, 0.02 * expected,
                                       atol=1e-14, rtol=0.9)

        if keep_runs_results:
            for runs_expect, expected in zip(m_res.runs_expect, results):
                for expect in runs_expect:
                    np.testing.assert_allclose(expect, expected,
                                               atol=1e-14, rtol=0.1)
            if include_no_jump:
                assert len(m_res.deterministic_trajectories) == 1
        self._check_types(m_res)
        assert m_res.average_final_state is not None
        assert m_res.stats['end_condition'] == "unknown"

    @pytest.mark.parametrize('keep_runs_results', [True, False])
    @pytest.mark.parametrize('include_no_jump', [True, False])
    @pytest.mark.parametrize('dm', [True, False])
    def test_multitraj_state(self, keep_runs_results, include_no_jump, dm):
        N = 5
        ntraj = 25
        opt = fill_options(keep_runs_results=keep_runs_results)
        m_res = MultiTrajResult([], opt)
        self._fill_trajectories(m_res, N, ntraj, dm=dm,
                                include_no_jump=include_no_jump)

        np.testing.assert_allclose(np.array(m_res.times), np.arange(N))

        for i in range(N):
            assert m_res.average_states[i] == qutip.fock_dm(N, i)
        assert m_res.average_final_state == qutip.fock_dm(N, N-1)

        if keep_runs_results:
            assert len(m_res.runs_states) == 25
            assert len(m_res.runs_states[0]) == N
            for i in range(ntraj):
                expected = qutip.basis(N, N-1)
                if dm:
                    expected = expected.proj()
                assert m_res.runs_final_states[i] == expected

    @pytest.mark.parametrize('keep_runs_results', [True, False])
    @pytest.mark.parametrize('include_no_jump', [True, False])
    @pytest.mark.parametrize('targettol', [
        pytest.param(0.1, id='atol'),
        pytest.param([0.001, 0.1], id='rtol'),
        pytest.param([[0.001, 0.1], [0.1, 0]], id='tol_per_e_op'),
    ])
    def test_multitraj_targettol(self, keep_runs_results,
                                 include_no_jump, targettol):
        N = 10
        ntraj = 1000
        opt = fill_options(
            keep_runs_results=keep_runs_results, store_states=True
        )
        m_res = MultiTrajResult([qutip.num(N), qutip.qeye(N)], opt, stats={})
        m_res.add_end_condition(ntraj, targettol)
        self._fill_trajectories(m_res, N, ntraj, noise=0.1,
                                include_no_jump=include_no_jump)

        assert m_res.stats['end_condition'] == "target tolerance reached"
        assert m_res.num_trajectories <= 500

    def test_multitraj_steadystate(self):
        N = 5
        ntraj = 100
        opt = fill_options()
        m_res = MultiTrajResult([], opt, stats={})
        m_res.add_end_condition(1000)
        self._fill_trajectories(m_res, N, ntraj)
        assert m_res.stats['end_condition'] == "timeout"
        assert m_res.steady_state() == qutip.qeye(5) / 5

    @pytest.mark.parametrize('keep_runs_results', [True, False])
    def test_repr(self, keep_runs_results):
        N = 10
        ntraj = 10
        opt = fill_options(keep_runs_results=keep_runs_results)
        m_res = MultiTrajResult([], opt)
        self._fill_trajectories(m_res, N, ntraj)
        repr = m_res.__repr__()
        assert "Number of trajectories: 10" in repr
        if keep_runs_results:
            assert "Trajectories saved." in repr

    @pytest.mark.flaky(reruns=2)
    @pytest.mark.parametrize('keep_runs_results1', [True, False])
    @pytest.mark.parametrize('keep_runs_results2', [True, False])
    def test_merge_result(self, keep_runs_results1, keep_runs_results2):
        N = 10
        opt = fill_options(
            keep_runs_results=keep_runs_results1, store_states=True
        )
        m_res1 = MultiTrajResult([qutip.num(10)], opt, stats={"run time": 1})
        self._fill_trajectories(m_res1, N, 10, noise=0.1)

        opt = fill_options(
            keep_runs_results=keep_runs_results2, store_states=True
        )
        m_res2 = MultiTrajResult([qutip.num(10)], opt, stats={"run time": 2})
        self._fill_trajectories(m_res2, N, 30, noise=0.1)

        merged_res = m_res1 + m_res2
        assert merged_res.num_trajectories == 40
        assert len(merged_res.seeds) == 40
        assert len(merged_res.times) == 10
        assert len(merged_res.e_ops) == 1
        self._check_types(merged_res)
        np.testing.assert_allclose(merged_res.average_expect[0],
                                   np.arange(10), rtol=0.15)
        np.testing.assert_allclose(
            np.diag(sum(merged_res.average_states).full()),
            np.ones(N),
            rtol=0.1
        )
        assert bool(merged_res.trajectories) == (
            keep_runs_results1 and keep_runs_results2
        )
        assert merged_res.stats["run time"] == 3

    def _random_ensemble(self, abs_weights=True, collapse=False, trace=False,
                         time_dep_weights=False, cls=MultiTrajResult):
        dim = 10
        ntraj = 10
        tlist = [1, 2, 3]
        if abs_weights:
            # The trajectory with fixed weight is not counted.
            ntraj += 1

        opt = fill_options(
            keep_runs_results=False, store_states=True, store_final_state=True
        )
        res = cls([qutip.num(dim)], opt, stats={"run time": 0,
                                                "num_collapse": 2})

        for j in range(ntraj):
            traj = Result(res._raw_ops, res.options)
            seeds = self.random_generator.integers(10_000, size=len(tlist))
            for t, seed in zip(tlist, seeds):
                random_state = qutip.rand_ket(dim, seed=seed)
                traj.add(t, random_state)

            if collapse:
                traj.collapse = []
                for _ in range(self.random_generator.integers(5)):
                    traj.collapse.append(
                        (self.random_generator.uniform(tlist[0], tlist[-1]),
                         self.random_generator.integers(2)))
            if trace:
                traj.trace = self.random_generator.random(len(tlist))

            if abs_weights and j==0:
                res.add_deterministic(traj, self.random_generator.random())
            else:
                res.add((0, traj, self.random_generator.random()))

        return res

    @pytest.mark.parametrize('abs_weights1', [True, False])
    @pytest.mark.parametrize('abs_weights2', [True, False])
    @pytest.mark.parametrize('p', [0, 0.1, 1, None])
    def test_merge_weights(self, abs_weights1, abs_weights2, p):
        ensemble1 = self._random_ensemble(abs_weights1)
        ensemble2 = self._random_ensemble(abs_weights2)
        merged = ensemble1.merge(ensemble2, p=p)

        if p is None:
            p = 0.5

        np.testing.assert_almost_equal(
            merged.expect[0],
            p * ensemble1.expect[0] + (1 - p) * ensemble2.expect[0]
        )

        assert merged.final_state == (
            p * ensemble1.final_state + (1 - p) * ensemble2.final_state
        )

        for state1, state2, state in zip(
                ensemble1.states, ensemble2.states, merged.states):
            assert state == p * state1 + (1 - p) * state2

    @pytest.mark.parametrize('p', [0, 0.1, 1, None])
    def test_merge_mcresult(self, p):
        ensemble1 = self._random_ensemble(collapse=True, cls=McResult)
        ensemble2 = self._random_ensemble(collapse=True, cls=McResult)
        merged = ensemble1.merge(ensemble2, p=p)

        if p is None:
            p = 0.5

        assert merged.num_trajectories == len(merged.collapse)

        for c1, c2, c in zip(ensemble1.photocurrent,
                             ensemble2.photocurrent,
                             merged.photocurrent):
            np.testing.assert_almost_equal(c, p * c1 + (1 - p) * c2)

    @pytest.mark.parametrize('p', [0, 0.1, 1, None])
    def test_merge_nmmcresult(self, p):
        ensemble1 = self._random_ensemble(
            collapse=True, trace=True, cls=NmmcResult)
        ensemble2 = self._random_ensemble(
            collapse=True, trace=True, cls=NmmcResult)
        merged = ensemble1.merge(ensemble2, p=p)

        if p is None:
            p = 0.5

        np.testing.assert_almost_equal(
            merged.trace, p * ensemble1.trace + (1 - p) * ensemble2.trace)


# ── Visualisation tests ───────────────────────────────────────────

@pytest.fixture()
def plt():
    return pytest.importorskip("matplotlib.pyplot",
                               reason="matplotlib required")


def _make_plot_result(e_ops, solver="test_solver"):
    """Build a Result with 10 time steps for plotting tests."""
    N = 5
    res = Result(e_ops, fill_options(), solver=solver)
    for i in range(10):
        res.add(i * 0.1, qutip.basis(N, min(i, N - 1)))
    return res


@pytest.fixture()
def _close_figures(plt):
    yield
    plt.close("all")


@pytest.mark.usefixtures("_close_figures")
class TestResultPlotExpect:

    def test_returns_fig_and_axes(self, plt):
        import matplotlib
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a])
        fig, axes = result.plot_expect()
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(axes, matplotlib.axes.Axes)

    def test_number_of_lines(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a, a + a.dag()])
        fig, axes = result.plot_expect()
        assert len(axes.get_lines()) == 2
        fig, axes = result.plot_expect(which=0)
        assert len(axes.get_lines()) == 1

    def test_auto_labels_from_list(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a, a + a.dag()])
        fig, axes = result.plot_expect()
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert texts == ["e_ops[0]", "e_ops[1]"]

    def test_labels_from_dict_keys(self):
        a = qutip.destroy(5)
        result = _make_plot_result(
            {"number": a.dag() * a, "field": a + a.dag()}
        )
        fig, axes = result.plot_expect()
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert "number" in texts
        assert "field" in texts

        fig, axes = result.plot_expect(which="number")
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert "number" in texts
        assert "field" not in texts

    def test_solver_name_as_title(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a], solver="mesolve")
        fig, axes = result.plot_expect()
        assert axes.get_title() == "mesolve"

    def test_custom_title(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a], solver="mesolve")
        fig, axes = result.plot_expect(title="Custom")
        assert axes.get_title() == "Custom"

    def test_custom_axis_labels(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a])
        fig, axes = result.plot_expect(xlabel="t (ns)", ylabel="<n>")
        assert axes.get_xlabel() == "t (ns)"
        assert axes.get_ylabel() == "<n>"

    def test_legend_off(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a])
        fig, axes = result.plot_expect(show_legend=False)
        assert axes.get_legend() is None

    def test_user_provided_axes(self, plt):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a])
        fig_in, ax_in = plt.subplots()
        fig_out, ax_out = result.plot_expect(axes=ax_in)
        assert ax_out is ax_in

    def test_user_provided_fig(self, plt):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a])
        fig_in = plt.figure()
        fig_out, ax_out = result.plot_expect(fig=fig_in)
        assert fig_out is fig_in

    def test_no_eops_raises(self):
        result = _make_plot_result([])
        with pytest.raises(ValueError, match="No expectation-value data"):
            result.plot_expect()

    def test_custom_labels(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a, a + a.dag()])
        fig, axes = result.plot_expect(labels=["photon #", "quadrature"])
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert texts == ["photon #", "quadrature"]

    def test_colors(self):
        a = qutip.destroy(5)
        result = _make_plot_result([a.dag() * a, a + a.dag()])
        fig, axes = result.plot_expect(colors=["r", "g"])
        texts = [line.get_color() for line in axes.get_lines()]
        assert texts == ["r", "g"]

    def test_fancy_e_ops_keys(self):
        a = qutip.destroy(5)
        result = _make_plot_result({
            (): a.dag() * a,
            10: a.dag() * a,
            None: a.dag() * a,
        })
        # Empty tuple is a keys
        fig, axes = result.plot_expect(which=())
        assert len(axes.get_lines()) == 1
        fig, axes = result.plot_expect(which=((), None))
        assert len(axes.get_lines()) == 2
        fig, axes = result.plot_expect(which=10)
        assert len(axes.get_lines()) == 1
        fig, axes = result.plot_expect(which=(None, 0, 1, 2))
        assert len(axes.get_lines()) == 4
        # None default to all take priority
        fig, axes = result.plot_expect(which=None)
        assert len(axes.get_lines()) == 3
        # Can repeat which.
        fig, axes = result.plot_expect(which=[0] * 10, separate_axes=True)
        assert len(axes) == 10

@pytest.mark.usefixtures("_close_figures")
class TestMcResultPlotExpect:

    @staticmethod
    def _run_mc(**kwargs):
        H = 2 * np.pi * qutip.num(3)
        psi0 = qutip.basis(3, 2)
        tlist = np.linspace(0, 0.5, 11)
        c_ops = [0.5 * qutip.destroy(3)]
        a = qutip.destroy(3)
        defaults = dict(
            H=H, state=psi0, tlist=tlist, c_ops=c_ops,
            e_ops=[a.dag() * a], ntraj=5,
        )
        defaults.update(kwargs)
        return qutip.mcsolve(**defaults)

    def test_average_only(self):
        import matplotlib
        result = self._run_mc()
        fig, axes = result.plot_expect(
            show_average=True,
            show_trajectories=0,
            show_std_band=True,
        )
        assert len(axes.get_lines()) == 1
        assert any(
            isinstance(coll, matplotlib.collections.PolyCollection)
            for coll in axes.collections
        )
        assert not any(
            isinstance(cont, matplotlib.container.ErrorbarContainer)
            for cont in axes.containers
        )  # No errorbar per default

    def test_trajectories_and_average(self):
        import matplotlib
        result = self._run_mc(
            options={"keep_runs_results": True},
        )
        fig, axes = result.plot_expect(
            show_average=True,
            show_trajectories=3,
            show_error_bar=True,
        )
        assert len(axes.get_lines()) == 1 + 3 + 1
        assert any(
            isinstance(cont, matplotlib.container.ErrorbarContainer)
            for cont in axes.containers
        )
        assert not any(
            isinstance(coll, matplotlib.collections.PolyCollection)
            for coll in axes.collections
        )  # No std band per default

    def test_trajectories_only(self):
        result = self._run_mc(
            options={"keep_runs_results": True},
        )
        fig, axes = result.plot_expect(
            show_average=False, show_trajectories=2,
        )
        assert len(axes.get_lines()) == 2

    def test_trajectories_capped(self):
        result = self._run_mc(
            ntraj=3, options={"keep_runs_results": True},
        )
        fig, axes = result.plot_expect(
            show_average=False, show_trajectories=100,
        )
        assert len(axes.get_lines()) == 3

    def test_percentile(self):
        a = qutip.destroy(3)
        result = self._run_mc(
            ntraj=20,
            options={"keep_runs_results": False},
            e_ops=[a @ a.dag(), a.dag() @ a]
        )
        fig, axes = result.plot_expect(
            which=[0],
            show_average=True,
            show_percentile=[0.2, 0.4, 0.7],
        )
        assert len(axes.get_lines()) == 4

    def test_percentile_traj(self):
        a = qutip.destroy(3)
        result = self._run_mc(
            ntraj=20,
            options={"keep_runs_results": True},
            e_ops=[a @ a.dag(), a.dag() @ a]
        )
        fig, axes = result.plot_expect(
            show_average=True,
            show_percentile=[0.2, 0.4, 0.7],
            percentile_source="traj",
        )
        assert len(axes.get_lines()) == 8

    def test_nothing_to_plot_raises(self):
        result = self._run_mc()
        with pytest.raises(ValueError, match="Nothing to plot"):
            result.plot_expect(show_average=False, show_trajectories=0)

    def test_no_traj_warns_and_falls_back(self):
        result = self._run_mc()
        with pytest.warns(UserWarning, match="Trajectories are not saved"):
            fig, axes = result.plot_expect(
                show_average=True, show_trajectories=5,
            )
        assert len(axes.get_lines()) == 1

    def test_avg_label_suffix_with_trajectories(self):
        result = self._run_mc(
            options={"keep_runs_results": True},
        )
        fig, axes = result.plot_expect(
            show_average=True,
            show_trajectories=2,
            show_percentile=[0.1, 0.9],
        )
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert any("(avg)" in t for t in texts)
        assert any("(traj)" in t for t in texts)
        assert any("(percentiles)" in t for t in texts)
        assert len(texts) == 3

    def test_dict_labels_mc(self):
        a = qutip.destroy(3)
        result = self._run_mc(
            e_ops={"photons": a.dag() * a, "norm": qutip.qeye(3)},
        )
        fig, axes = result.plot_expect(which="photons")
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert texts == ["photons"]

    def test_colors_and_labels(self):
        a = qutip.destroy(3)
        result = self._run_mc(
            e_ops={"photons": a.dag() * a, "norm": a.dag() + a},
        )
        fig, axes = result.plot_expect(
            labels=["photon #", "quadrature"],
            colors=["g", "r"],
        )
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert texts == ["photon #", "quadrature"]
        colors = [t.get_color() for t in axes.get_lines()]
        assert colors == ["g", "r"]

    def test_legend_off(self):
        result = self._run_mc()
        fig, axes = result.plot_expect(show_legend=False)
        assert axes.get_legend() is None

    def test_fancy_e_ops_keys(self):
        a = qutip.destroy(3)
        result = self._run_mc(e_ops = {
            (): a.dag() * a,
            10: a.dag() * a,
            None: a.dag() * a,
        })
        # Empty tuple is a keys
        fig, axes = result.plot_expect(which=())
        assert len(axes.get_lines()) == 1
        fig, axes = result.plot_expect(which=((), None))
        assert len(axes.get_lines()) == 2
        fig, axes = result.plot_expect(which=10)
        assert len(axes.get_lines()) == 1
        fig, axes = result.plot_expect(which=(None, 0, 1, 2))
        assert len(axes.get_lines()) == 4
        # None default to all take priority
        fig, axes = result.plot_expect(which=None)
        assert len(axes.get_lines()) == 3
        # Can repeat which
        fig, axes = result.plot_expect(which=[0] * 10, separate_axes=True)
        assert len(axes) == 10


@pytest.mark.usefixtures("_close_figures")
class TestMcResultPlotPhotocurrent:

    @staticmethod
    def _run_mc():
        H = 2 * np.pi * qutip.num(3)
        psi0 = qutip.basis(3, 2)
        tlist = np.linspace(0, 0.5, 21)
        c_ops = [0.5 * qutip.destroy(3), 0.1 * qutip.create(3)]
        return qutip.mcsolve(H, psi0, tlist, c_ops, ntraj=5)

    def test_returns_fig_and_axes(self, plt):
        import matplotlib
        result = self._run_mc()
        fig, axes = result.plot_photocurrent()
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(axes, matplotlib.axes.Axes)

    def test_one_line_per_c_op(self):
        import matplotlib
        result = self._run_mc()
        fig, axes = result.plot_photocurrent()
        assert len(axes.get_lines()) == 2
        assert not any(
            isinstance(cont, matplotlib.container.ErrorbarContainer)
            for cont in axes.containers
        )  # No errorbar per default

    def test_correct_time_length(self):
        result = self._run_mc()
        fig, axes = result.plot_photocurrent()
        line = axes.get_lines()[0]
        assert len(line.get_xdata()) == len(result.times) - 1

    def test_custom_title(self):
        result = self._run_mc()
        fig, axes = result.plot_photocurrent(title="PC")
        assert axes.get_title() == "PC"

    def test_user_provided_axes(self, plt):
        result = self._run_mc()
        fig_in, ax_in = plt.subplots()
        fig_out, ax_out = result.plot_photocurrent(axes=ax_in)
        assert ax_out is ax_in

    def test_error_bars(self):
        import matplotlib
        result = self._run_mc()
        fig, axes = result.plot_photocurrent(which=0, show_error_bar=True)
        assert any(
            isinstance(cont, matplotlib.container.ErrorbarContainer)
            for cont in axes.containers
        )
        assert len(axes.get_lines()) == 2  # data + error bar

    def test_trajectories(self):
        result = self._run_mc()
        fig, axes = result.plot_photocurrent(which=[0], show_trajectories=3)
        assert len(axes.get_lines()) == 4
        fig, axes = result.plot_photocurrent(which=0, show_trajectories=100)
        assert len(axes.get_lines()) == 6

    def test_legend_off(self):
        result = self._run_mc()
        fig, axes = result.plot_photocurrent(show_legend=False)
        assert axes.get_legend() is None

    def test_colors_and_labels(self):
        result = self._run_mc()
        fig, axes = result.plot_photocurrent(
            labels=["destroy", "create"],
            colors=["r", "g"],
        )
        texts = [t.get_text() for t in axes.get_legend().get_texts()]
        assert texts == ["destroy", "create"]
        colors = [t.get_color() for t in axes.get_lines()]
        assert colors == ["r", "g"]

    def test_violin_plot(self):
        import matplotlib.collections as collections
        result = self._run_mc()
        fig, axes = result.plot_photocurrent(show_violin=True)
        assert len([
            1
            for coll in axes.collections
            if isinstance(coll, collections.PolyCollection)
        ])
