#!/usr/bin/env python3
"""Fault injection against a temporary copy of one accepted unit."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_unit as v

source = v.unit_dir('supervised_mlp', 250, 0, 0)
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    for name in ('result.json', 'oof_predictions.parquet'):
        shutil.copy2(source / name, d / name)
    (d / 'readout.pth').symlink_to(source / 'readout.pth')
    v.unit_dir = lambda *_: d
    assert v.validate('supervised_mlp', 250, 0, 0, check_weights=True)
    print('PASS_original')
    original = (d / 'result.json').read_text()
    rep = json.loads(original); rep['config']['budget'] = 500
    (d / 'result.json').write_text(json.dumps(rep))
    try: v.validate('supervised_mlp', 250, 0, 0, check_weights=False)
    except ValueError: print('PASS_wrong_budget')
    else: raise AssertionError('wrong budget accepted')
    (d / 'result.json').write_text(original)
    frame = pd.read_parquet(d / 'oof_predictions.parquet')
    frame.loc[0, 'id'] = 'CORRUPTED_ID'
    frame.to_parquet(d / 'oof_predictions.parquet')
    try: v.validate('supervised_mlp', 250, 0, 0, check_weights=False)
    except ValueError: print('PASS_wrong_id')
    else: raise AssertionError('wrong ID accepted')
    shutil.copy2(source / 'oof_predictions.parquet', d / 'oof_predictions.parquet')
    rep = json.loads(original); rep['metrics']['mae'] += 0.1
    (d / 'result.json').write_text(json.dumps(rep))
    try: v.validate('supervised_mlp', 250, 0, 0, check_weights=False)
    except ValueError: print('PASS_wrong_metric')
    else: raise AssertionError('wrong metric accepted')
    (d / 'result.json').write_text(original)
    (d / 'readout.pth').unlink()
    try: v.validate('supervised_mlp', 250, 0, 0, check_weights=False)
    except ValueError: print('PASS_missing_weight')
    else: raise AssertionError('missing weight accepted')
