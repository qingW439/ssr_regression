#!/usr/bin/env python3
"""Build the complete M1 V2 experimental ledger and final report.

The ledger has one row per expected formal stage (30 units x 13 stages per
budget), with status, path and SHA256.  It also records the frozen config/data
hashes, every quarantine/failure event, the real recovery drill and the 15-fold
OOF summaries.  It never modifies a formal artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
OUT = A / 'm1_v2_final'
CANONICAL_BUDGETS = (500, 250, 1000)
STUDENT_ARM_NAMES = {'hs': 'H-S', 'hdtm': 'HDT-M', 'hdtd': 'HDT-D',
                     'hu': 'H-U', 'pce': 'P-CE', 'rankup3d': 'RankUp-3D'}
DIMS = ('V', 'A', 'D')
METRICS = ('mae', 'ccc', 'pearson', 'srcc', 'r2')


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def stage_files(marker: Path):
    if marker.name == 'result.json':
        d = marker.parent
        names = ['result.json', 'oof_predictions.parquet', 'base.pth', 'readout.pth', 'checkpoint.pth']
        return [d / n for n in names if (d / n).is_file()]
    return [marker] if marker.is_file() else []


def load_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default if default is not None else {}


def ledger_rows(budgets, do_hash: bool):
    rows, files_rows = [], []
    for b in budgets:
        audit = load_json(OUT / f'audits/audit_budget_{b}.json')
        records = []
        for key in ('valid', 'invalid', 'missing'):
            for rec in audit.get(key, []):
                rr = dict(rec)
                rr['status'] = key.upper()
                records.append(rr)
        for rec in records:
            marker = Path(rec['path'])
            files = stage_files(marker)
            hashes = {}
            total = 0
            for p in files:
                try:
                    size = p.stat().st_size
                    hashes[str(p)] = {'bytes': size,
                                      'sha256': sha_file(p) if do_hash else None,
                                      'exists': True}
                    total += size
                    if p.name in ('result.json', 'oof_predictions.parquet') or marker.name != 'result.json':
                        files_rows.append({'budget': b, 'unit': rec['unit'], 'stage': rec['stage'],
                                           'path': str(p), 'bytes': size,
                                           'sha256': hashes[str(p)]['sha256']})
                except Exception as exc:
                    hashes[str(p)] = {'bytes': None, 'sha256': None, 'error': str(exc)}
            rows.append({'budget': b, 'unit': rec['unit'], 'seed': rec.get('seed'),
                         'fold': rec.get('fold'), 'init': rec.get('init'),
                         'stage': rec['stage'], 'status': 'VALID' if rec['status'] == 'VALID' else rec['status'],
                         'path': str(marker), 'bytes': total, 'files': hashes,
                         'issues': rec.get('issues', [])})
    return rows, files_rows


def config_hashes(budgets, rows):
    freeze = load_json(OUT / 'FINAL_CODE_SHA256.json')
    cfg = {'git_head': freeze.get('git_head'), 'worktree_clean': freeze.get('worktree_clean'),
           'code_sha256': freeze.get('files', {}), 'budgets': budgets,
           'data': {}, 'init': {}, 'audits': {}, 'smoke': {},
           'execution': {}, 'recovery': {}}
    for rel in ('data/emobank_protocol_v2/DATASET_MANIFEST.json',
                'data/emobank_protocol_v2/HASHES.json',
                'data/emobank_protocol_v2/unlabeled_pool.parquet',
                'data/emobank_protocol_v2/unlabeled_ids.npy'):
        p = A / rel
        if p.is_file():
            cfg['data'][rel] = sha_file(p)
    for b in budgets:
        for s in range(3):
            p = A / f'data/emobank_protocol_v2/labeled/lb{b}_s{s}.parquet'
            if p.is_file():
                cfg['data'][str(p.relative_to(A))] = sha_file(p)
        for rel in (f'm1_v2_final/audits/audit_budget_{b}.json',
                    f'm1_v2_final/audits/summary_budget_{b}.json'):
            p = A / rel
            if p.is_file():
                cfg['audits'][rel] = sha_file(p)
    for rel in ('pretrained/roberta-base/model.safetensors',
                'pretrained/roberta-base-uvr-v2/model.safetensors',
                'pretrained/roberta-base-uvr-v2/INIT_MANIFEST.json',
                'pretrained/roberta-base-uvr-v2/ACCESS_TRACE.json'):
        p = A / rel
        if p.is_file():
            cfg['init'][rel] = sha_file(p)
    for rel in ('m1_v2_final/_smoke_all/SMOKE_RESULTS.json',
                'm1_v2_final/SMOKE_VERIFIED.json',
                'm1_v2_final/SMOKE_RESULTS_FINAL.json',
                'm1_v2_final/PREFLIGHT_REPORT.json',
                'm1_v2_final/RECOVERY_DRILL.json',
                'm1_v2_final/HU_RECOVERY_RETRAIN.json',
                'm1_v2_final/EXECUTION_MANIFEST.json',
                'm1_v2_final/FINAL_CODE_SHA256.json',
                'm1_v2_final/FINAL_CONFIG_SHA256.json'):
        p = A / rel
        if p.is_file():
            cfg['recovery'][rel] = sha_file(p)
    return cfg


def failure_records():
    out = {'failure_dirs': [], 'stage_failure_markers': [], 'quarantines': [],
           'recovery_drill': load_json(OUT / 'RECOVERY_DRILL.json'),
           'hu_recovery': load_json(OUT / 'HU_RECOVERY_RETRAIN.json'),
           'supervisor': {}}
    for base in (OUT / 'failures', A / 'm1_v2_final/formal/failures'):
        if not base.exists():
            continue
        for p in sorted(base.iterdir()):
            if p.is_dir():
                rec = {'path': str(p)}
                rec['meta'] = load_json(p / 'meta.json', {})
                tb = p / 'traceback.txt'
                rec['traceback_tail'] = tb.read_text(errors='replace').splitlines()[-20:] if tb.is_file() else []
                out['failure_dirs'].append(rec)
            elif p.is_file():
                out['stage_failure_markers'].append({'path': str(p),
                                                     'text': p.read_text(errors='replace')[:2000]})
    for q in sorted((A / 'm1_v2_final/formal/quarantine').rglob('_quarantine.json')):
        out['quarantines'].append(load_json(q))
    old = A / 'm1_v2_final/formal/quarantine/old_hu_path'
    if old.exists():
        out['legacy_quarantine'] = {'path': str(old),
                                    'files': [str(p) for p in old.rglob('*') if p.is_file()]}
    sup = load_json(OUT / 'SUPERVISOR_STATE.json')
    out['supervisor'] = {k: sup.get(k) for k in (
        'started', 'restarts', 'status', 'code_drift', 'budgets',
        'budget_status', 'current_budget', 'last_check')}
    return out


def pct(x):
    return 'n/a' if x is None else f'{x:.4f}'


def build_report(budgets, ledger, cfg, failures):
    lines = ['# M1 V2 正式实验结果总报告', '',
             f'- 生成时间：{ledger["generated"]}',
             f'- Git HEAD：`{cfg.get("git_head")}`',
             f'- 预算顺序：{" → ".join(map(str, budgets))}',
             f'- 总账阶段：{len(ledger["stages"])}', '',
             '## 1. 批次验收', '',
             '| 预算 | 期望阶段 | 有效 | 无效 | 缺失 | 完整单元 | 严格通过 |',
             '|---:|---:|---:|---:|---:|---:|---|']
    for b in budgets:
        a = load_json(OUT / f'audits/audit_budget_{b}.json')
        s = a.get('summary', {})
        lines.append(f'| {b} | {s.get("expected", 390)} | {s.get("valid", 0)} | '
                     f'{s.get("invalid", 0)} | {s.get("missing", 0)} | '
                     f'{s.get("units_complete", 0)}/30 | {s.get("strict_pass")} |')
    lines += ['', '## 2. 每批 15 折 OOF 指标（macro，15 个 seed×fold 单元均值）', '',
              '| 预算 | 模型 | MAE | CCC | Pearson | SRCC | R² |', '|---:|---|---:|---:|---:|---:|---:|']
    for b in budgets:
        summ = load_json(OUT / f'audits/summary_budget_{b}.json')
        for m in summ.get('models', []):
            x = m.get('unit_fold_mean', {})
            lines.append(f'| {b} | {m.get("model")} | {pct(x.get("mae"))} | {pct(x.get("ccc"))} | '
                         f'{pct(x.get("pearson"))} | {pct(x.get("srcc"))} | {pct(x.get("r2"))} |')
    lines += ['', '### 2.1 分维度（V/A/D，50/100/200 标签模型均值）', '',
              '| 预算 | 模型 | V MAE | V CCC | A MAE | A CCC | D MAE | D CCC |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for b in budgets:
        summ = load_json(OUT / f'audits/summary_budget_{b}.json')
        for m in summ.get('models', []):
            d = m.get('per_dim_unit_fold_mean', {})
            lines.append(f'| {b} | {m.get("model")} | {pct(d.get("V", {}).get("mae"))} | '
                         f'{pct(d.get("V", {}).get("ccc"))} | {pct(d.get("A", {}).get("mae"))} | '
                         f'{pct(d.get("A", {}).get("ccc"))} | {pct(d.get("D", {}).get("mae"))} | '
                         f'{pct(d.get("D", {}).get("ccc"))} |')
    lines += ['', '## 3. 阶段计数', '',
              '| 预算 | 教师 | 融合 | H-U target | H-S | HDT-M | HDT-D | H-U | P-CE pretrain | P-CE student | RankUp-3D |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for b in budgets:
        c = {k: 0 for k in ('teacher', 'fused', 'hu_target', 'hs', 'hdtm', 'hdtd', 'hu',
                            'pce_pretrain', 'pce', 'rankup3d')}
        for r in ledger['stages']:
            if r['budget'] != b:
                continue
            st = r['stage']
            if st.startswith('teacher'):
                c['teacher'] += 1
            elif st in c:
                c[st] += 1
        lines.append(f'| {b} | {c["teacher"]} | {c["fused"]} | {c["hu_target"]} | {c["hs"]} | '
                     f'{c["hdtm"]} | {c["hdtd"]} | {c["hu"]} | {c["pce_pretrain"]} | {c["pce"]} | {c["rankup3d"]} |')
    lines += ['', '## 4. 初始化与数据协议', '',
              f'- 无标签池：6000 条，ID/文本均与标签、DEV、TEST 隔离（详见 PREFLIGHT_REPORT.json）。',
              f'- UVR-v2 权重 SHA256：`{cfg.get("init", {}).get("pretrained/roberta-base-uvr-v2/model.safetensors")}`',
              f'- Raw 权重 SHA256：`{cfg.get("init", {}).get("pretrained/roberta-base/model.safetensors")}`',
              f'- INIT_MANIFEST：见 `m1_v2_final/CONFIG_SHA256_FINAL.json`。', '',
              '## 5. 失败与恢复', '',
              f'- 运行失败目录：{len(failures.get("failure_dirs", []))}',
              f'- 阶段失败标记：{len(failures.get("stage_failure_markers", []))}',
              f'- 隔离记录：{len(failures.get("quarantines", []))}',
              f'- 真实中断恢复演练：{failures.get("recovery_drill", {}).get("PASS")}',
              f'- 旧 H-U f0 重跑：{failures.get("hu_recovery", {}).get("PASS")}', '',
              '## 6. 产物', '',
              '- `M1_V2_LEDGER.json` / `M1_V2_LEDGER.csv`：1170 阶段总账。',
              '- `ARTIFACT_SHA256.csv`：关键产物文件级 SHA256。',
              '- `CONFIG_SHA256_FINAL.json`：代码、数据、初始化、审计与配置哈希。',
              '- `FAILURES_AND_RECOVERIES.json`：失败、隔离、恢复链。',
              '- 每批 OOF：`m1_v2_final/reports/budget_{250,500,1000}/`。', '',
              '## 7. 结论', '',
              f'- 正式队列状态：`{ledger.get("status")}`',
              f'- 严格验收：`{ledger.get("strict_pass")}`']
    p = OUT / 'M1_V2_FORMAL_FINAL_REPORT.md'
    p.write_text('\n'.join(lines) + '\n')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    ap.add_argument('--no-hash', action='store_true')
    a = ap.parse_args()
    budgets = canonical_budgets(a.budgets)
    rows, files_rows = ledger_rows(budgets, not a.no_hash)
    cfg = config_hashes(budgets, rows)
    failures = failure_records()
    strict = all(load_json(OUT / f'audits/audit_budget_{b}.json').get('summary', {}).get('strict_pass')
                 for b in budgets)
    if a.no_hash:
        strict = strict and all(r['status'] == 'VALID' for r in rows)
    status = 'M1_V2_FORMAL_COMPLETE' if strict else 'INCOMPLETE_OR_FAILED'
    ledger = {'status': status, 'strict_pass': strict, 'budgets': budgets,
              'generated': __import__('time').strftime('%F %T'),
              'git_head': cfg.get('git_head'), 'stage_count': len(rows),
              'stages': rows,
              'summary': {str(b): load_json(OUT / f'audits/audit_budget_{b}.json').get('summary', {})
                          for b in budgets}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'M1_V2_LEDGER.json').write_text(json.dumps(ledger, indent=2) + '\n')
    with open(OUT / 'M1_V2_LEDGER.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['budget', 'unit', 'seed', 'fold', 'init', 'stage', 'status', 'path', 'bytes'])
        for r in rows:
            w.writerow([r['budget'], r['unit'], r['seed'], r['fold'], r['init'], r['stage'],
                        r['status'], r['path'], r['bytes']])
    with open(OUT / 'ARTIFACT_SHA256.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['budget', 'unit', 'stage', 'path', 'bytes', 'sha256'])
        for r in files_rows:
            w.writerow([r['budget'], r['unit'], r['stage'], r['path'], r['bytes'], r['sha256']])
    (OUT / 'CONFIG_SHA256_FINAL.json').write_text(json.dumps(cfg, indent=2) + '\n')
    (OUT / 'FAILURES_AND_RECOVERIES.json').write_text(json.dumps(failures, indent=2) + '\n')
    report = build_report(budgets, ledger, cfg, failures)
    print(json.dumps({'status': status, 'strict_pass': strict, 'stages': len(rows),
                      'report': str(report)}, indent=2))
    return 0 if strict else 1


if __name__ == '__main__':
    raise SystemExit(main())
