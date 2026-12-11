#!/usr/bin/env python3
"""Generate reorganization inventory/report deliverables."""
import json
import subprocess
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
MG = ROOT / '06_Management' / 'inventory'
EB = ROOT / '01_EmoBank'
MG.mkdir(parents=True, exist_ok=True)

def run(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120).stdout
    except Exception as e:
        return f'ERR {e}'

def du(p):
    out = run(['du', '-sh', str(p)]).strip().split('\t')[0]
    return out

# 1. tree
lines = []
for base in ['01_EmoBank', '02_MixedEmotions', '03_Tourism', '04_Shared', '05_History', '06_Management']:
    b = ROOT / base
    if not b.exists():
        continue
    lines.append(f'{base}/')
    for d in sorted(b.iterdir()):
        if d.is_dir():
            lines.append(f'  {d.name}/')
            if base == '01_EmoBank' and d.name == 'experiments':
                for g in sorted(d.iterdir()):
                    if g.is_dir():
                        models = [x.name for x in sorted(g.iterdir()) if x.is_dir()]
                        lines.append(f'    {g.name}/ ({len(models)} models: {", ".join(models)})')
(MG / 'PROJECT_DIRECTORY_TREE.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

# 2. storage summary
sizes = {d: du(ROOT / d) for d in ['m1_clean_final', 'matched', 'legacy_runs', 'third_party', 'envs', 'pretrained', 'm1_cache_gate', 'data'] if (ROOT / d).exists()}
free = run(['df', '-h', '/root/autodl-tmp']).strip().split('\n')[-1]
tot = run(['du', '-sh', str(ROOT)]).strip().split('\t')[0]
(MG / 'STORAGE_SUMMARY.md').write_text(
    '# STORAGE SUMMARY\n\n整理方式：逻辑目录 + 符号链接（同一文件系统，无复制，磁盘占用不变）。\n\n'
    f'- rankup_project 总占用：{tot}\n- 磁盘：{free}\n\n## 关键目录\n' +
    '\n'.join(f'- {k}: {v}' for k, v in sizes.items()) + '\n\n'
    '## 说明\n所有 `01_EmoBank/...` 下的单元均为指向原物理路径的符号链接，未移动/复制大文件，磁盘释放量=0（符合 12G 余量约束）。\n',
    encoding='utf-8')

# 3. archive gaps
(MG / 'ARCHIVE_GAPS.md').write_text(
    '# ARCHIVE GAPS（真实缺口，不填补、不重训）\n\n'
    '| 缺口 | 数量 | 实际影响 |\n|---|---|---|\n'
    '| 250 标签 H-U/P-CE/T-HS/HDT-D 的 base/readout 权重（4090 本机） | 60 单元 | 权重在 4090D（`m1_clean_final/.../students/{hu,pce,ths,hdtd}_s*_f*`），本机仅 OOF；可推理需 4090D |\n'
    '| 1000 标签外部原架构 SSR-RCUS | 14 单元 | 按任务要求不补（已有 1/15） |\n'
    '| 逐折分布教师模型权重 | 未定位 | 仅有 180 份独立分布预测 + 45 融合产物；记录缺口，不重训 |\n'
    '| 250 标签点教师模型权重 | 未找到 | 记录缺口；500 点教师 60 逐折归档保留 |\n'
    '| GaussianMatch 正式单元 | 0 | 暂缓（v1 缺 MixUp，未作为正式结果） |\n'
    '\nSRV-SLSTM 已完成 45 单元（已归档 `05_History/closed_methods`），不进入正式主表。\n',
    encoding='utf-8')

# 4. branch inventory
branches = run(['git', 'branch', '-vv'], cwd=ROOT/'ssr_compare')
tags = run(['git', 'tag', '--list'], cwd=ROOT/'ssr_compare')
worktrees = run(['git', 'worktree', 'list'], cwd=ROOT/'ssr_compare')
remotes = run(['git', 'remote', '-v'], cwd=ROOT/'ssr_compare')
(MG / 'BRANCH_INVENTORY.md').write_text(
    '# BRANCH / TAG / WORKTREE INVENTORY（ssr_compare）\n\n'
    '## remotes\n```\n' + remotes + '```\n'
    '## branches\n```\n' + branches + '```\n'
    '## tags\n```\n' + tags + '```\n'
    '## worktrees\n```\n' + worktrees + '```\n',
    encoding='utf-8')

print('generated', [p.name for p in sorted(MG.iterdir())])
