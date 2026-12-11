import numpy as np
import pytest
import qutip
from qutip.core.dimensions import from_tensor_rep, to_tensor_rep
from qutip.core.einsum import einsum

# Helpers for einsum test:
_cx = qutip.Qobj(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    dims=[[2, 2], [2, 2]],
)
_cx_dag = _cx.dag()
_rho_01 = qutip.ket2dm(
    qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
)
_thermal_dm_2q = qutip.tensor(
    qutip.thermal_dm(2, 1), qutip.thermal_dm(2, 1)
)
_L1 = qutip.spre(qutip.tensor(qutip.sigmax(), qutip.sigmay()))
_L2 = qutip.spost(qutip.tensor(qutip.sigmaz(), qutip.sigmax()))
_oper_ket = qutip.operator_to_vector(
    qutip.tensor(qutip.sigmax(), qutip.sigmay())
)
_oper_bra = _oper_ket.dag()
_ket_12q = qutip.rand_ket([2] * 12, seed=1)
_qubit_super = qutip.rand_super([2], seed=1)
_qutrit_super = qutip.rand_super([3], seed=2)
_super_a = qutip.rand_super([2, 3], seed=3)
_super_b = qutip.rand_super([2, 3], seed=4)
_dm_ket = qutip.operator_to_vector(qutip.rand_dm([2, 3], seed=5))
_qutrit_to_qubit = qutip.Qobj([[1, 2, 3], [4, 5, 6]])
_rectangular_super = qutip.sprepost(_qutrit_to_qubit, _qutrit_to_qubit.dag())
_nested_super = qutip.Qobj(
    qutip.rand_unitary(16, seed=6).full(), dims=[_qubit_super.dims] * 2,
)


@pytest.mark.parametrize(["subscripts", "operands", "expected", "out_dims"], [
    pytest.param("ii", [qutip.sigmaz()], 0, None),
    pytest.param("ij,ji", [qutip.sigmaz(), qutip.sigmaz()], 2, None),
    pytest.param(
        "ijij", [_thermal_dm_2q], 1, None,
    ),
    pytest.param(
        "ikjl,jm->ikml",
        [qutip.tensor(qutip.sigmaz(), qutip.sigmaz()), qutip.sigmaz()],
        qutip.tensor(qutip.qeye(2), qutip.sigmaz()),
        None,
    ),
    pytest.param(
        "abcd,cdef->abef",
        [_cx, _rho_01],
        _cx @ _rho_01,
        None,
        id="density_matrix_left_multiplication",
    ),
    pytest.param(
        "cdef,efgh->cdgh",
        [_rho_01, _cx_dag],
        _rho_01 @ _cx_dag,
        None,
        id="density_matrix_right_multiplication",
    ),
    pytest.param(
        "abcd,cdef,efgh->abgh",
        [_cx, _rho_01, _cx_dag],
        _cx @ _rho_01 @ _cx_dag,
        None,
        id="density_matrix_conjugation",
    ),
    pytest.param(
        "ijklabcd,abcdmnop->ijklmnop",
        [_L1, _L2],
        _L1 @ _L2,
        _L1.dims,
        id="superoperator_multiplication",
    ),
    pytest.param(
        "abcdefgh,efghijkl->abcdijkl",
        [_super_a, _super_b],
        from_tensor_rep(
            to_tensor_rep(_super_a @ _super_b), [[2, 3, 2, 3]] * 2,
        ),
        [[2, 3, 2, 3]] * 2,
        id="superoperator_multiplication_flat_out_dims",
    ),
    pytest.param(
        "ab,bcdez->acdez",
        [qutip.sigmax(), _dm_ket],
        qutip.spre(qutip.tensor(qutip.sigmax(), qutip.qeye(3))) @ _dm_ket,
        _dm_ket.dims,
        id="operator_on_operator_ket_out_dims",
    ),
    pytest.param(
        "ab,cd->acbd",
        [_qutrit_to_qubit, _qutrit_to_qubit.dag().trans()],
        _rectangular_super,
        _rectangular_super.dims,
        id="sprepost_from_operators_out_dims",
    ),
    pytest.param(
        "yijkl,ijklz->",
        [_oper_bra, _oper_ket],
        complex(_oper_bra @ _oper_ket),
        None,
        id="operator_ket_bra_inner_product",
    ),
    pytest.param(
        "ij,jk", [qutip.sigmax(), qutip.sigmaz()],
        qutip.sigmax() @ qutip.sigmaz(), None,
        id="implicit_output",
    ),
    pytest.param(
        "ij,ja->ia", [qutip.sigmax(), qutip.basis(2, 0)],
        qutip.basis(2, 1), None,
        id="operator_on_ket",
    ),
    pytest.param(
        "ai,ib->", [qutip.basis(2, 0).dag(), qutip.basis(2, 0)],
        1, None,
        id="bra_ket_inner_product",
    ),
    pytest.param(
        "Ac,abcdefghijklZ->abAdefghijklZ", [qutip.sigmax(), _ket_12q],
        qutip.expand_operator(qutip.sigmax(), [2] * 12, 2) @ _ket_12q, None,
        id="gate_on_12_qubit_ket",
    ),
])
def test_einsum(subscripts, operands, expected, out_dims):
    res = einsum(subscripts, *operands, out_dims=out_dims)
    scalar = not isinstance(expected, qutip.Qobj)
    assert isinstance(res, complex if scalar else qutip.Qobj)
    assert res == expected


@pytest.mark.parametrize(["subscripts", "operands"], [
    pytest.param(
        "ij", [qutip.sigmax()],
        id="single_operand_no_contraction",
    ),
    pytest.param(
        "ij->ji", [qutip.sigmay()],
        id="single_operand_transpose",
    ),
    pytest.param(
        "ijkl->kjil",
        [qutip.tensor(qutip.sigmam(), qutip.sigmaz())],
        id="single_operand_permutation",
    ),
    pytest.param(
        "cdef,ghef->cdgh",
        [_rho_01, _cx],
        id="col_col_contraction",
    ),
    pytest.param(
        "ij,jk->ki",
        [qutip.sigmax(), qutip.sigmaz()],
        id="output_col_before_row",
    ),
    pytest.param(
        "ikjl,jm->mlik",
        [qutip.tensor(qutip.sigmaz(), qutip.sigmaz()), qutip.sigmaz()],
        id="output_col_before_row_composite",
    ),
])
def test_einsum_rejects_implicit_transpose(subscripts, operands):
    with pytest.raises(ValueError):
        einsum(subscripts, *operands)


@pytest.mark.parametrize(["subscripts", "operands", "out_dims"], [
    pytest.param(
        "ij,jk->ik", [qutip.sigmax()], None,
        id="too_few_operands",
    ),
    pytest.param(
        "ijk", [qutip.sigmax()], None,
        id="too_many_labels",
    ),
    pytest.param(
        "ij,jk->ik", [qutip.sigmax(), qutip.sigmaz()], [[4], [1]],
        id="out_dims_with_other_shape",
    ),
])
def test_einsum_rejects_bad_input(subscripts, operands, out_dims):
    with pytest.raises(ValueError):
        einsum(subscripts, *operands, out_dims=out_dims)


@pytest.mark.parametrize(["subscripts", "operands", "expected"], [
    pytest.param(
        "abcdefgh,efghijkl->abcdijkl", [_super_a, _super_b],
        _super_a @ _super_b,
        id="super_super",
    ),
    pytest.param(
        "abcdefgh,efghz->abcdz", [_super_a, _dm_ket],
        _super_a @ _dm_ket,
        id="super_operator_ket",
    ),
    pytest.param(
        "zabcd,abcdefgh->zefgh", [_dm_ket.dag(), _super_b],
        _dm_ket.dag() @ _super_b,
        id="operator_bra_super",
    ),
    pytest.param(
        "abcdz,zefgh->abcdefgh", [_dm_ket, _dm_ket.dag()],
        _dm_ket @ _dm_ket.dag(),
        id="operator_ket_operator_bra",
    ),
    pytest.param(
        "abcdefgh,efghijkl,ijklmnop->abcdmnop",
        [_super_a, _super_b, _super_a],
        _super_a @ _super_b @ _super_a,
        id="three_supers",
    ),
    pytest.param(
        "abcd,cdef->abef", [_rectangular_super, _rectangular_super.dag()],
        _rectangular_super @ _rectangular_super.dag(),
        id="rectangular_super",
    ),
    pytest.param(
        "abcdefgh,efghijkl->abcdijkl",
        [qutip.to_choi(_super_a), qutip.to_choi(_super_b)],
        qutip.to_choi(_super_a) @ qutip.to_choi(_super_b),
        id="choi",
    ),
    pytest.param(
        "abcdefgh,efghijkl->abcdijkl", [qutip.to_choi(_super_a), _super_b],
        qutip.to_choi(_super_a) @ _super_b,
        id="choi_rows_super_columns",
    ),
    pytest.param(
        "abcdefgh,efghijkl->abcdijkl", [_nested_super, _nested_super],
        _nested_super @ _nested_super,
        id="super_of_super",
    ),
    pytest.param(
        "abcd,efgh->abefcdgh", [_qubit_super, _qutrit_super],
        qutip.tensor(_qubit_super, _qutrit_super),
        id="tensor",
    ),
    pytest.param(
        "abcd,efgh->aebfcgdh", [_qubit_super, _qutrit_super],
        qutip.super_tensor(_qubit_super, _qutrit_super),
        id="super_tensor",
    ),
    pytest.param(
        "abcdefgh,efghijkl->abcdijkl",
        [qutip.tensor(_qubit_super, _qutrit_super)] * 2,
        qutip.tensor(
            _qubit_super @ _qubit_super, _qutrit_super @ _qutrit_super,
        ),
        id="tensor_of_supers",
    ),
    pytest.param(
        "abcd,ecfdz->eafbz", [_qutrit_super, _dm_ket],
        qutip.super_tensor(qutip.to_super(qutip.qeye(2)), _qutrit_super)
        @ _dm_ket,
        id="super_on_one_subsystem_of_operator_ket",
    ),
    pytest.param(
        "abcd,ecfdghij->eafbghij", [_qutrit_super, _super_a],
        qutip.super_tensor(qutip.to_super(qutip.qeye(2)), _qutrit_super)
        @ _super_a,
        id="super_on_one_subsystem_of_super",
    ),
    pytest.param(
        "abcdefgh,efghijkl->badcijkl", [_super_a, _super_b],
        qutip.to_super(qutip.swap(2, 3)) @ _super_a @ _super_b,
        id="swapped_subsystems",
    ),
])
def test_einsum_superoperators(subscripts, operands, expected):
    res = einsum(subscripts, *operands)
    assert res == expected
    assert res.superrep == expected.superrep  # Qobj equality does not compare superrep


@pytest.mark.parametrize(["subscripts", "operands", "flat_dims"], [
    pytest.param(
        "ab,bcdez->acdez", [qutip.sigmax(), _dm_ket],
        [[2, 3, 2, 3], [1]],
        id="operator_on_operator_ket",
    ),
    pytest.param(
        "abcdz,ze->abcde", [_dm_ket, qutip.basis(2, 0).dag()],
        [[2, 3, 2, 3], [2]],
        id="operator_ket_times_bra",
    ),
    pytest.param(
        "abcdefgh,efghijkl->cdabijkl", [_super_a, _super_b],
        [[2, 3, 2, 3], [2, 3, 2, 3]],
        id="columns_before_rows",
    ),
    pytest.param(
        "abcd,efgh->aebfcgdh", [qutip.to_choi(_qubit_super), _qutrit_super],
        [[2, 3, 2, 3], [2, 3, 2, 3]],
        id="choi_and_super_in_rows",
    ),
    pytest.param(
        "abcdefgh,efghijkl->acbdikjl",
        [qutip.rand_super([2, 1], seed=7)] * 2,
        [[2, 2, 1, 1], [2, 2, 1, 1]],
        id="super_of_size_1",
    ),
])
def test_einsum_flat_output(subscripts, operands, flat_dims):
    tensors = [to_tensor_rep(operand) for operand in operands]
    expected = from_tensor_rep(np.einsum(subscripts, *tensors), flat_dims)
    assert einsum(subscripts, *operands) == expected
