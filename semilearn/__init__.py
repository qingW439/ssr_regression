# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""SemiLearn public API with lazy, call-time loading of heavy backends.

Importing :mod:`semilearn` must not pull in algorithms, CV/audio datasets or
optional third-party backends.  The historical names remain available.
"""
from __future__ import annotations

import importlib

_LAZY = {
    'BasicDataset': 'semilearn.datasets.cv_datasets.datasetbase',
}

__all__ = ['get_dataset', 'get_data_loader', 'get_net_builder', 'get_algorithm',
           'split_ssl_data', 'BasicDataset']


def _call(module_name, attr):
    def fn(*args, **kwargs):
        return getattr(importlib.import_module(module_name), attr)(*args, **kwargs)
    fn.__name__ = attr
    fn.__doc__ = f'Lazy wrapper for {module_name}.{attr}.'
    return fn


get_dataset = _call('semilearn.core.utils', 'get_dataset')
get_data_loader = _call('semilearn.core.utils', 'get_data_loader')
get_net_builder = _call('semilearn.core.utils', 'get_net_builder')
get_algorithm = _call('semilearn.algorithms', 'get_algorithm')


def split_ssl_data(*args, **kwargs):
    from semilearn.datasets import split_ssl_data as fn
    return fn(*args, **kwargs)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'semilearn' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
