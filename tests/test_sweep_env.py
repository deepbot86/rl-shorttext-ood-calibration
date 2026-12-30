"""Each sweep worker caps OpenBLAS threads: on machines with more than 128 cores an uncapped OpenBLAS (built for <= 128
threads) aborts with "too many memory regions" during the GMM refit (seen as rc=-11).

  pytest tests/test_sweep_env.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_sweep  # noqa: E402


def test_worker_env_caps_openblas_threads_below_its_build_limit(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    e = run_sweep.env_for(3, str(tmp_path), offline=True)
    assert e["CUDA_VISIBLE_DEVICES"] == "3"
    assert 1 <= int(e["OPENBLAS_NUM_THREADS"]) <= 128


def test_an_explicit_openblas_setting_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    assert run_sweep.env_for(0, str(tmp_path), offline=False)["OPENBLAS_NUM_THREADS"] == "4"
