import os

# The app's arrays are small: BLAS/OpenMP worker pools only add spin-wait load (a live run showed ~5 cores). Set KINETIC_THREADS to override.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("KINETIC_THREADS", "1"))
