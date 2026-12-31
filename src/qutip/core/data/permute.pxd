#cython: boundscheck=False, wraparound=False, initializedcheck=False

from qutip.core.data.csr cimport CSR
from qutip.core.data.dense cimport Dense

cpdef CSR indices_csr(CSR matrix, object row_perm=*, object col_perm=*)
cpdef CSR dimensions_csr(CSR matrix, object dimensions, object order)
cpdef CSR tensor_csr(CSR matrix, object tensor_shape, object order, object out_shape)
cpdef Dense tensor_dense(Dense matrix, object tensor_shape, object order, object out_shape)
