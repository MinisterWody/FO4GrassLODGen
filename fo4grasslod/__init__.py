"""FO4GrassLODGen: Fallout 4 grass cache to xLODGen object-LOD build resources."""

import os as _os

__version__ = "0.2.9.93"

# One BLAS thread per process. The build runs one worker process per CPU, and
# numpy's OpenBLAS would otherwise start a thread per CPU in every one of them for each matrix
# product, which then fight over the cores (28 x 28 threads on a 28-thread CPU). Set before
# numpy is loaded; the worker processes inherit it. A value the user set is kept. (Not
# OMP_NUM_THREADS: texconv compresses on the CPU with OpenMP and should keep its threads.)
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_name, '1')
