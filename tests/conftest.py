"""Shared test fixtures for isolating process-global random-number generators."""

from __future__ import annotations

import numpy as np
import pytest
import random
import torch

from train import _available_mps_rng_backend


@pytest.fixture
def preserve_global_rng_state():
    """Restore NumPy, CPU, CUDA and MPS RNG state after a test."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    mps_backend = _available_mps_rng_backend()
    mps_state = (
        mps_backend.get_rng_state() if mps_backend is not None else None
    )

    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if mps_backend is not None and mps_state is not None:
            mps_backend.set_rng_state(mps_state.cpu())
