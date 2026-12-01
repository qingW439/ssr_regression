# Copyright (c) Microsoft Corporation.
# Modifications Copyright (c) 2024 Pin-Yen Huang.
# Licensed under the MIT License.
"""NLP dataset registry with lazy task imports."""
from __future__ import annotations

import importlib

_LAZY = {
    'get_nlp_dataset': 'semilearn.datasets.nlp_datasets.get_dataset',
    'YELP_REVIEW': 'semilearn.datasets.nlp_datasets.yelp_review',
    'AMAZON_REVIEW': 'semilearn.datasets.nlp_datasets.amazon_review',
}

__all__ = list(_LAZY)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'semilearn.datasets.nlp_datasets' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
