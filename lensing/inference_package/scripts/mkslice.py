"""mkslice.py OUT.npy N -- carve the first N rows of the public test file to a standalone .npy.

The deploy gate needs an ARBITRARY maps file to point `JP_TESTMAPS` at; a leading slice of the
public test set is the one such file whose correct answer is already cached, which is what makes
the gate a gate.  Written to node-local $SLURM_TMPDIR by the caller, never to the project tree.
"""
import sys

import numpy as np

DATA = "/data/lensing"
TEST = f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    a = np.load(TEST, mmap_mode="r")
    sl = np.asarray(a[:n])
    assert sl.shape == (n, 132019), sl.shape
    np.save(out, sl)
    print(f"[+] wrote {out} shape={sl.shape} dtype={sl.dtype}", flush=True)


if __name__ == "__main__":
    main()
