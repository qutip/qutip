import pytest
import functools
import os
import sys
import tempfile
import numpy as np
import hashlib
import warnings


def clean_cache():
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    except ImportError:
        comm = None
        rank = 0

    if rank == 0:
        from qutip.core.coefficient import clean_compiled_coefficient
        clean_compiled_coefficient(True)

    if comm is not None:
        comm.Barrier()


# Ensure the latest version of string coefficient is tested
# Ran once first since string coeficient are defined outside tests...
clean_cache()


def _add_repeats_if_marked(metafunc):
    """
    If the metafunc is marked with the 'repeat' mark, then add the requisite
    number of repeats via parametrisation.
    """
    marker = metafunc.definition.get_closest_marker('repeat')
    if marker:
        count = marker.args[0]
        metafunc.fixturenames.append('_repeat_count')
        metafunc.parametrize('_repeat_count',
                             range(count),
                             ids=[f"rep({x+1})" for x in range(count)])


def _skip_cython_tests_if_unavailable(item):
    """
    Skip the current test item if Cython is unavailable for import, or isn't a
    high enough version.
    """
    if item.get_closest_marker("requires_cython"):
        # importorskip rather than mark.skipif because this way we get pytest's
        # version-handling semantics.
        pytest.importorskip('Cython', minversion='0.14')
        pytest.importorskip('filelock')


@pytest.hookimpl(trylast=True)
def pytest_generate_tests(metafunc):
    _add_repeats_if_marked(metafunc)


def pytest_runtest_setup(item):
    _skip_cython_tests_if_unavailable(item)
    if (sys.platform == "emscripten"
            and item.get_closest_marker("requires_multiprocessing")):
        pytest.skip("multiprocessing is not available on emscripten")


@pytest.fixture
def in_temporary_directory():
    """
    Creates a temporary directory for the lifetime of the fixture and changes
    into it.  All relative paths used will be in the temporary directory, and
    everything will automatically be cleaned up at the end of the fixture's
    life.
    """
    previous_dir = os.getcwd()
    with tempfile.TemporaryDirectory() as temporary_dir:
        os.chdir(temporary_dir)
        yield
        # pytest should catch exceptions occuring in functions using the
        # fixture, so this should always be called.  We want it here rather
        # than outside to prevent the case of the directory failing to be
        # removed because it is 'busy'.
        os.chdir(previous_dir)


def pytest_collection_modifyitems(config, items):
    # Check if pytest-mpi flags were passed on the command line
    with_mpi = config.getoption("--with-mpi", default=False)
    only_mpi = config.getoption("--only-mpi", default=False)

    if with_mpi or only_mpi:
        return

    skip_mpi = pytest.mark.skip(
        reason="MPI tests are skipped by default; pass --with-mpi or --only-mpi to run."
    )
    for item in items:
        if "mpi" in item.keywords:
            item.add_marker(skip_mpi)


SEEDSEQ = np.random.SeedSequence()


class NotReprGenerator(np.random.Generator):
    """
    Numpy generator without repr for test listing.
    Usual repr is "Generator(PCG64) at 0x7ECCB9C91000" which is not useful
    in a test name.
    """
    def __repr__(self):
        return ""


@pytest.fixture
def random_generator(request):
    # We avoid using the spawn to create a seed that do not change with test
    # order.
    # The seed is determined from the global seed and test name
    test_name = request.node.nodeid.split("::")[-1].encode("utf-8")
    name_hash = int(hashlib.sha256(test_name).hexdigest()[:32], 16)
    # pytest-rerunfailures's flaky rerun count
    rerun = getattr(request.node, "execution_count", 1)
    seed = (SEEDSEQ.entropy + name_hash + rerun) % 2**128
    request.node.user_properties.append(("numpy_generator", seed))
    default = np.random.default_rng(seed)
    yield NotReprGenerator(default._bit_generator)


@pytest.fixture
def with_seeded_random(request):
    test_name = request.node.nodeid.split("::")[-1].encode("utf-8")
    name_hash = int(hashlib.sha256(test_name).hexdigest()[:8], 16)
    seed = (SEEDSEQ.entropy + name_hash) % 2**32
    request.node.user_properties.append(("numpy_global_seed", seed))
    np.random.seed(seed)
    yield None


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    # Print the seeds at the end of error messages
    outcome = yield
    report = outcome.get_result()

    if report.when == "call" and report.failed:
        if item.user_properties:
            props_str = "\n".join([
                f"{name}: {value}" for name, value in item.user_properties
            ])
            report.longrepr = f"{report.longrepr}\n\n{props_str}"


def pytest_sessionstart(session):
    print("Run global seed:", SEEDSEQ.entropy)
    default_type = type(np.random.default_rng().bit_generator)
    print("Type of bit generator:", default_type.__name__)


def pytest_report_header(config):
    import qutip
    return f"qutip: {qutip.__version__} ({os.path.dirname(qutip.__file__)})"
