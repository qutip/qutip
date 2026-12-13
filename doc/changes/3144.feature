`tensor_swap` no longer builds a dense array for sparse inputs: CSR and Dia inputs now give a CSR result, through the new `data.permute.tensor` function.
