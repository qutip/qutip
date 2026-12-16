import importlib
import multiprocessing
import sys
import time
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from qutip.solver.parallel import (
    parallel_map, serial_map, loky_pmap, mpi_pmap, MapExceptions
)

settings_module = importlib.import_module("qutip.settings")

_MPI_MAP_KW = {"path": [str(Path(__file__).resolve().parents[2])]}


@pytest.mark.parametrize(
    ("version", "platform", "expected"),
    [
        ((3, 12), "linux", "fork"),
        ((3, 14), "linux", "fork"),
        ((3, 14), "darwin", "fork"),
        ((3, 14), "win32", None),
        ((3, 15), "linux", None),
        ((3, 15), "darwin", None),
        ((3, 15), "win32", None),
    ],
)
def test_initial_mp_context(monkeypatch, version, platform, expected):
    monkeypatch.setattr(settings_module.sys, "version_info", version)
    monkeypatch.setattr(settings_module.sys, "platform", platform)
    monkeypatch.setattr(settings_module.multiprocessing, "get_context", lambda name: name)
    assert settings_module.Settings().mp_context == expected


def test_mp_context_override():
    settings = settings_module.Settings()
    context = multiprocessing.get_context("spawn")
    settings.mp_context = context
    assert settings.mp_context is context
    settings.mp_context = "spawn"
    assert settings.mp_context.get_start_method() == "spawn"
    settings.mp_context = None
    assert settings.mp_context is None
    with pytest.raises(ValueError):
        settings.mp_context = "invalid"
    with pytest.raises(TypeError):
        settings.mp_context = 42
    assert settings.mp_context is None


def _func1(x):
    return x**2


def _func2(x, a, b, c, d=0, e=0, f=0):
    assert d > 0
    assert e > 0
    assert f > 0
    time.sleep(np.random.rand() * 0.1)  # random delay
    return x**2

@pytest.mark.parametrize('map', [
    pytest.param(parallel_map, id='parallel_map',
                 marks=pytest.mark.requires_multiprocessing),
    pytest.param(loky_pmap, id='loky_pmap'),
    pytest.param(mpi_pmap, id='mpi_pmap', marks=pytest.mark.mpi),
    pytest.param(serial_map, id='serial_map'),
])
@pytest.mark.parametrize('num_cpus',
                         [1, 2],
                         ids=['1', '2'])
def test_map(map, num_cpus, with_seeded_random):
    if map is loky_pmap:
        pytest.importorskip("loky")
    if map is mpi_pmap:
        pytest.importorskip("mpi4py")

    args = (1, 2, 3)
    kwargs = {'d': 4, 'e': 5, 'f': 6}
    map_kw = {
        'timeout': threading.TIMEOUT_MAX,
        'num_cpus': num_cpus,
    }
    if map is mpi_pmap:
        map_kw.update(_MPI_MAP_KW)

    x = np.arange(10)
    y1 = [_func1(xx) for xx in x]

    y2 = map(_func2, x, args, kwargs, map_kw=map_kw)
    assert ((np.array(y1) == np.array(y2)).all())


@pytest.mark.parametrize('map', [
    pytest.param(parallel_map, id='parallel_map',
                 marks=pytest.mark.requires_multiprocessing),
    pytest.param(loky_pmap, id='loky_pmap'),
    pytest.param(mpi_pmap, id='mpi_pmap', marks=pytest.mark.mpi),
    pytest.param(serial_map, id='serial_map'),
])
@pytest.mark.parametrize('num_cpus',
                         [1, 2],
                         ids=['1', '2'])
def test_map_accumulator(map, num_cpus, with_seeded_random):
    if map is loky_pmap:
        pytest.importorskip("loky")
    if map is mpi_pmap:
        pytest.importorskip("mpi4py")

    args = (1, 2, 3)
    kwargs = {'d': 4, 'e': 5, 'f': 6}
    map_kw = {
        'timeout': threading.TIMEOUT_MAX,
        'num_cpus': num_cpus,
    }
    if map is mpi_pmap:
        map_kw.update(_MPI_MAP_KW)
    y2 = []

    x = np.arange(10)
    y1 = [_func1(xx) for xx in x]

    map(_func2, x, args, kwargs, reduce_func=y2.append, map_kw=map_kw)
    assert ((np.array(sorted(y1)) == np.array(sorted(y2))).all())


class CustomException(Exception):
    pass


def func(i):
    if i % 2 == 1:
        raise CustomException(f"Error in subprocess {i}")
    return i


@pytest.mark.parametrize('map', [
    pytest.param(parallel_map, id='parallel_map',
                 marks=pytest.mark.requires_multiprocessing),
    pytest.param(loky_pmap, id='loky_pmap'),
    pytest.param(mpi_pmap, id='mpi_pmap', marks=pytest.mark.mpi),
    pytest.param(serial_map, id='serial_map'),
])
def test_map_pass_error(map):
    kwargs = {}
    if map is loky_pmap:
        pytest.importorskip("loky")
    if map is mpi_pmap:
        pytest.importorskip("mpi4py")
        # do not use default value for num_cpus for mpi_pmap
        kwargs = {'map_kw': {'num_cpus': 1, **_MPI_MAP_KW}}

    with pytest.raises(CustomException) as err:
        map(func, range(10), **kwargs)
    assert "Error in subprocess" in str(err.value)


@pytest.mark.parametrize('map', [
    pytest.param(parallel_map, id='parallel_map',
                 marks=pytest.mark.requires_multiprocessing),
    pytest.param(loky_pmap, id='loky_pmap'),
    pytest.param(mpi_pmap, id='mpi_pmap', marks=pytest.mark.mpi),
    pytest.param(serial_map, id='serial_map'),
])
def test_map_store_error(map):
    map_kw = {"fail_fast": False}
    if map is loky_pmap:
        pytest.importorskip("loky")
    if map is mpi_pmap:
        pytest.importorskip("mpi4py")
        # do not use default value for num_cpus for mpi_pmap
        map_kw.update({'num_cpus': 1, **_MPI_MAP_KW})

    with pytest.raises(MapExceptions) as err:
        map(func, range(10), map_kw=map_kw)
    map_error = err.value
    assert "iterations failed" in str(map_error)
    for iter, error in map_error.errors.items():
        assert isinstance(error, CustomException)
        assert f"Error in subprocess {iter}" == str(error)
    for n, result in enumerate(map_error.results):
        if n % 2 == 0:
            # Passed
            assert result == n
        else:
            assert result is None


@pytest.mark.parametrize('map', [
    pytest.param(parallel_map, id='parallel_map',
                 marks=pytest.mark.requires_multiprocessing),
    pytest.param(loky_pmap, id='loky_pmap'),
    pytest.param(mpi_pmap, id='mpi_pmap', marks=pytest.mark.mpi),
    pytest.param(serial_map, id='serial_map'),
])
def test_map_early_end(map):
    kwargs = {}
    if map is loky_pmap:
        pytest.importorskip("loky")
    if map is mpi_pmap:
        pytest.importorskip("mpi4py")
        # do not use default value for num_cpus for mpi_pmap
        kwargs = {'map_kw': {'num_cpus': 1, **_MPI_MAP_KW}}

    results = []

    def reduce_func(result):
        results.append(result)
        return 5 - len(results)

    map(_func1, range(100), reduce_func=reduce_func, **kwargs)

    assert len(results) < 100


def _fake_loky_tracker_module(fd):
    tracker = types.SimpleNamespace(_fd=fd)
    return types.SimpleNamespace(_resource_tracker=tracker)


@pytest.mark.mpi
def test_mpi_pmap_loky_imported_but_not_running(monkeypatch):
    # Having loky's resource tracker module loaded is not enough to block
    # mpi_pmap: only a running tracker process (``_fd`` set) can deadlock MPI.
    pytest.importorskip("mpi4py")
    monkeypatch.setitem(
        sys.modules, "loky.backend.resource_tracker",
        _fake_loky_tracker_module(fd=None),
    )
    map_kw = {'num_cpus': 1, **_MPI_MAP_KW}
    result = mpi_pmap(_func1, range(3), map_kw=map_kw)
    assert result == [_func1(x) for x in range(3)]


@pytest.mark.mpi
def test_mpi_pmap_refuses_running_loky_tracker(monkeypatch):
    pytest.importorskip("mpi4py")
    monkeypatch.setitem(
        sys.modules, "loky.backend.resource_tracker",
        _fake_loky_tracker_module(fd=3),
    )
    map_kw = {'num_cpus': 1, **_MPI_MAP_KW}
    with pytest.raises(RuntimeError, match="resource tracker"):
        mpi_pmap(_func1, range(3), map_kw=map_kw)
