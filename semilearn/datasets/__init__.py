# Copyright (c) Microsoft Corporation.
# Modifications Copyright (c) 2024 Pin-Yen Huang.
# Licensed under the MIT License.
"""Dataset registry with lazy imports (no CV/audio/nlp backends on import)."""
from __future__ import annotations

import importlib

_LAZY = {
    'split_ssl_data': 'semilearn.datasets.utils',
    'get_collactor': 'semilearn.datasets.utils',
    'get_cv_dataset': 'semilearn.datasets.cv_datasets',
    'get_nlp_dataset': 'semilearn.datasets.nlp_datasets',
    'get_audio_dataset': 'semilearn.datasets.audio_datasets',
    'name2sampler': 'semilearn.datasets.samplers',
    'DistributedSampler': 'semilearn.datasets.samplers',
}

__all__ = list(_LAZY)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'semilearn.datasets' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
