"""Unified project/dataset path configuration for WQ research.

Defaults preserve the EmoBank layout (01_EmoBank). Switch dataset via WQ_DATASET env.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get('WQ_PROJECT_ROOT', '/root/autodl-tmp/rankup_project'))
DATASET = os.environ.get('WQ_DATASET', 'emobank')
SHARED_ROOT = PROJECT_ROOT / '04_Shared'

if DATASET == 'emobank':
    DATASET_ROOT = PROJECT_ROOT / '01_EmoBank'
    DATA_ROOT = DATASET_ROOT / 'data'
    PRETRAINED_ROOT = DATASET_ROOT / 'pretrained'
    TEACHER_ROOT = DATASET_ROOT / 'm1_clean_final'
    OUTPUT_ROOT = DATASET_ROOT / 'matched'
elif DATASET == 'mixedemotions':
    DATASET_ROOT = PROJECT_ROOT / '02_MixedEmotions'
    DATA_ROOT = DATASET_ROOT / 'data'
    PRETRAINED_ROOT = DATASET_ROOT / 'pretrained'
    TEACHER_ROOT = DATASET_ROOT / 'teachers'
    OUTPUT_ROOT = DATASET_ROOT / 'experiments'
else:
    raise ValueError(f'unknown WQ_DATASET={DATASET}')

def output_dir(budget: int, model: str, seed: int, fold: int) -> Path:
    return OUTPUT_ROOT / 'formal' / f'lb{budget}' / model / f'{model}_b{budget}_s{seed}_f{fold}'
