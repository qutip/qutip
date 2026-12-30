#cython: boundscheck=False, wraparound=False, initializedcheck=False

from qutip.core.data.csr cimport CSR

cpdef CSR indices_csr(CSR matrix, object row_perm=*, object col_perm=*)
cpdef CSR dimensions_csr(CSR matrix, object dimensions, object order)
cpdef CSR tensor_csr(CSR matrix, object shape, object order, object out_shape)
