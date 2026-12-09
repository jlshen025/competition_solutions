"""detmode.py -- make every GPU leg of the package re-run BIT-EXACTLY.

WHY.  The terms: "participants' code will be run with a different order of test sets. Getting
different results in this process will lead to disqualification."  Measured (E505/E506): the
deliverable run twice on the same maps differed -- msma features 7e-6..1e-5 (CUDA float atomics in
`scatter_add_`), the act gradient member 1.6e-10, the base extractors 6.9e-11.  Under
torch.use_deterministic_algorithms(True) + cudnn.deterministic + a fixed cuBLAS workspace every
in-process leg re-ran at exactly 0.0 with no warning (E505).

enable() must run BEFORE the process's first CUDA op (cuBLAS reads CUBLAS_WORKSPACE_CONFIG when
its handle is created).  It is called from the entry points only (deployall.main and each
extractor's __main__), never at import, so research scripts importing these modules are untouched.
warn_only=True: an op with no deterministic kernel warns instead of crashing a deciding run.
"""
import os


def enable():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return True
