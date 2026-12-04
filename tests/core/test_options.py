import pytest
import numpy

import qutip
from qutip.core.numpy_backend import np
from qutip import CoreOptions, settings


# Mocking JAX to demonstrate backend switching
class Mock_JAX:
    def sum(*a, **kw):
        return "jax_sum"

    def __getattr__(self, _):
        return "other"


mock_jax = Mock_JAX()
mock_np = numpy


class TestDefaultDType:
    def test_QobjCreation(self):
        with CoreOptions(default_dtype="CSR", default_dtype_scope="creation"):
            from_list = qutip.Qobj([[1, 0], [1,0]])
            from_array = qutip.Qobj(np.array([[1, 0], [1,0]]))
            assert from_list.dtype is qutip.core.data.CSR
            assert from_array.dtype is qutip.core.data.Dense

        with CoreOptions(default_dtype="CSR", default_dtype_scope="full"):
            from_list = qutip.Qobj([[1, 0], [1,0]])
            from_array = qutip.Qobj(np.array([[1, 0], [1,0]]))
            assert from_list.dtype is qutip.core.data.CSR
            assert from_array.dtype is qutip.core.data.CSR

    def test_dtype_dispatch(self):
        # CSR + Dense not implemented
        sparse = qutip.qeye(2, dtype="CSR")
        dense = qutip.qeye(2, dtype="Dense")
        with CoreOptions(default_dtype="CSR", default_dtype_scope="creation"):
            # sparse to dense is cheaper than the reverse.
            assert (sparse + dense).dtype is qutip.core.data.Dense
            assert (dense + dense).dtype is qutip.core.data.Dense

        with CoreOptions(default_dtype="CSR", default_dtype_scope="missing"):
            assert (sparse + dense).dtype is qutip.core.data.CSR
            assert (dense + dense).dtype is qutip.core.data.Dense

        with CoreOptions(default_dtype="CSR", default_dtype_scope="full"):
            assert (sparse + dense).dtype is qutip.core.data.CSR
            assert (dense + dense).dtype is qutip.core.data.CSR

    def test_dtype_group(self):
        qutip.core.data.to.register_group(
            ["test"],
            dense=qutip.core.data.Dia,
            sparse=qutip.core.data.Dia,
            diagonal=qutip.core.data.CSR
        )
        with CoreOptions(default_dtype="test"):
            # sparse to dense is cheaper than the reverse.
            assert qutip.qeye(3).dtype is qutip.core.data.CSR
            assert qutip.basis(2).dtype is qutip.core.data.Dia

        with CoreOptions(default_dtype="test", default_dtype_scope="full"):
            assert (
                qutip.qeye(3).dtype
                in (qutip.core.data.CSR, qutip.core.data.Dia)
            )
            assert (
                (-qutip.qeye(3, dtype="dense")).dtype in
                (qutip.core.data.CSR, qutip.core.data.Dia)
            )


class TestNumpyBackend:
    def test_getattr_numpy(self):
        with CoreOptions(numpy_backend=mock_np):
            assert np.sum([1, 2, 3]) == numpy.sum([1, 2, 3])
            assert np.sum is numpy.sum

    def test_coreoptions_setattr(self):
        with CoreOptions():
            settings.core["numpy_backend"] = mock_jax
            assert np.sum([1, 2, 3]) == "jax_sum"

    def test_getattr_jax(self):
        with CoreOptions(numpy_backend=mock_jax):
            assert np.sum([1, 2, 3]) == "jax_sum"


class TestOptionsOverhead:
    def test_context_only_applies_changed_options(self, monkeypatch):
        # Regression test for gh-3117. Entering and leaving a context used to
        # reapply every property of the options object, and each reapplication
        # rebuilds the dtype dispatch tables of all data layers.
        applied = []
        monkeypatch.setitem(
            CoreOptions._properties, "default_dtype_scope", applied.append
        )

        current = settings.core["default_dtype_scope"]
        with CoreOptions(default_dtype_scope=current):
            pass
        assert applied == []

    def test_setitem_only_rebuilds_on_effective_change(self):
        rebuilds = 0

        class DummyDispatcher:
            def rebuild_lookup(self):
                nonlocal rebuilds
                rebuilds += 1

        dummy = DummyDispatcher()
        dispatchers = qutip.core.data.to.dispatchers
        dispatchers.append(dummy)
        try:
            with CoreOptions():
                # Unchanged scope and alias-equivalent dtype should not rebuild.
                settings.core["default_dtype_scope"] = "creation"
                settings.core["default_dtype"] = "core"
                assert rebuilds == 0

                # Changing dtype to CSR rebuilds once; setting alias "csr" does not.
                settings.core["default_dtype"] = "CSR"
                assert rebuilds == 1
                settings.core["default_dtype"] = "csr"
                settings.core["default_dtype"] = qutip.core.data.CSR
                assert rebuilds == 1

                # Invalid scope still raises ValueError.
                with pytest.raises(ValueError):
                    settings.core["default_dtype_scope"] = "invalid"
        finally:
            dispatchers.remove(dummy)
