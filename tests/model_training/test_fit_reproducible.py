"""A CPU fit's bytes do not depend on the process's OpenMP pool (sdv-py #1635).

With ``subsample`` < 1 xgboost draws rows per thread, so an unpinned fit follows the pool size, and
the pool depended on import order: ``import sportsdataverse`` sets ``OMP_NUM_THREADS=1`` only if it
runs before xgboost starts its pool. Each fit runs in a fresh process with a different pool: the
two-point recipe (``subsample`` 0.9) through ``with_device``, as every trainer calls it.
"""

import subprocess
import sys
from pathlib import Path

_FIT = """
import hashlib
import numpy as np, xgboost as xgb
from cfb_model_build._xgb import with_device
from cfb_model_build.model_training import constants as C
rng = np.random.default_rng(1635)
X = np.c_[rng.normal(0, 7, 4000), rng.uniform(15, 40, 4000), rng.integers(-21, 22, 4000)]
y = (rng.random(4000) < 0.43).astype(int)
m = xgb.train(with_device(C.TWO_PT_PARAMS), xgb.DMatrix(X, label=y), num_boost_round=C.TWO_PT_NROUNDS)
print(hashlib.sha256(bytes(m.save_raw("ubj"))).hexdigest())
"""


def test_two_pt_fit_bytes_do_not_follow_the_openmp_pool(monkeypatch):
    python_dir = Path(__file__).resolve().parents[2] / "python"
    monkeypatch.delenv("CFB_XGB_DEVICE", raising=False)

    def fit(omp: str) -> str:
        monkeypatch.setenv("OMP_NUM_THREADS", omp)
        return subprocess.run(
            [sys.executable, "-c", _FIT],
            cwd=python_dir,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    assert fit("1") == fit("4")
