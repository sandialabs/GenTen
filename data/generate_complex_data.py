#!/usr/bin/env python3
"""Generate the complex test tensors used by the complex driver tests.

The tensors are exact rank-3 complex tensors of size 12 x 10 x 8, built
from random complex factor matrices.  About 30% of the factor entries are set to zero
so the tensor is sparse, which lets the same data be stored in both the
sparse and dense text formats:

  complex_data.txt        sparse (sptensor, one-based indices)
  complex_data_dense.txt  dense (tensor, column-major order)

The files use the GenTen text format with the 'complex' modifier on the
data type line, where each value is written as its real and imaginary
parts.  Run from this directory to regenerate them.
"""

import numpy as np

dims = (12, 10, 8)
rank = 3
rng = np.random.default_rng(2)

factors = []
for n in dims:
    a = rng.standard_normal((n, rank)) + 1j*rng.standard_normal((n, rank))
    a[rng.random((n, rank)) < 0.3] = 0.0
    factors.append(a)

x = np.einsum('ir,jr,kr->ijk', *factors)
fmt = '%.16e'

with open('complex_data_dense.txt', 'w') as f:
    f.write('tensor complex\n')
    f.write('%d\n' % len(dims))
    f.write(' '.join(str(n) for n in dims) + '\n')
    for v in x.flatten(order='F'):
        f.write((fmt + ' ' + fmt + '\n') % (v.real, v.imag))

subs = np.argwhere(x != 0.0)
with open('complex_data.txt', 'w') as f:
    f.write('sptensor indices-start-at-one complex\n')
    f.write('%d\n' % len(dims))
    f.write(' '.join(str(n) for n in dims) + '\n')
    f.write('%d\n' % len(subs))
    for s in subs:
        v = x[tuple(s)]
        f.write(' '.join(str(i+1) for i in s) +
                (' ' + fmt + ' ' + fmt + '\n') % (v.real, v.imag))
