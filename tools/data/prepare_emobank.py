#!/usr/bin/env python3
"""Run the archived clean protocol builder with explicit, isolated paths."""
import argparse
import csv
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAL = Path('/root/autodl-tmp/rankup_project/01_EmoBank').resolve()

def safe_output(path, work):
    path, work = path.expanduser().absolute(), work.expanduser().absolute()
    if work == FORMAL or FORMAL in work.parents or work in FORMAL.parents:
        raise ValueError('work directory overlaps formal assets')
    if path == work or work not in path.parents:
        raise ValueError('output must be a child of work directory')
    if path.exists() or path.is_symlink():
        raise ValueError('output already exists')
    for p in (path, *path.parents):
        if p.is_symlink():
            raise ValueError('output path contains a symlink')
    return path, work

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--dev', type=Path, required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261201)
    ap.add_argument('--unlabeled-size', type=int, default=6000)
    ap.add_argument('--budgets', default='250,500,1000')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--check', action='store_true', help='validate paths and parameters only')
    a = ap.parse_args()
    if (a.seed,a.unlabeled_size,a.budgets,a.seeds,a.folds) != (20261201,6000,'250,500,1000','0,1,2',5):
        ap.error('formal clean_v1 protocol parameters are frozen')
    out, work = safe_output(a.output,a.work_dir)
    for p in (a.raw,a.dev,a.test):
        if not p.is_file(): ap.error(f'missing input: {p}')
    if a.check:
        print('PASS: inputs present, frozen parameters, isolated output', out)
        return
    work.mkdir(parents=True,exist_ok=True)
    train_only = work/'train_only.csv'
    if train_only.exists() or train_only.is_symlink():
        ap.error('train_only.csv already exists in work directory')
    with a.raw.open(newline='',encoding='utf-8') as src:
        reader=csv.DictReader(src)
        if not {'split','id','text','V','A','D'} <= set(reader.fieldnames or []): ap.error('bad raw CSV columns')
        with train_only.open('w',newline='',encoding='utf-8') as dest:
            writer=csv.DictWriter(dest,fieldnames=reader.fieldnames,lineterminator='\n')
            writer.writeheader();writer.writerows(row for row in reader if row['split'].strip().lower()=='train')
    spec=importlib.util.spec_from_file_location('archived_clean_builder',HERE/'build_clean_protocol.py')
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    builder.TRAIN_ONLY=train_only;builder.SRC=a.raw;builder.DEV=a.dev;builder.TEST=a.test;builder.OUT=out
    builder.UNLABELED_SEED=a.seed;builder.SPLIT_SEED=a.seed
    builder.main()

if __name__=='__main__': main()
