"""Read-only fixed TRAIN batch audit; deliberately never opens DEV or TEST."""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path('/hy-tmp/rankup_project/Semi-Supervised-Regression')
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (
    GoldData, TextCollator, UnlabeledData, read_gold, read_unlabeled,
)
from scripts.vad_research.m0.hpl_core import VADUncertainty
from scripts.vad_research.m1.dimensional_utility import (
    per_dimension_unlabeled, virtual_utility_probe,
)
from scripts.vad_research.m1.train_m1_vad import pooled_features, move
from scripts.vad_research.m1.utility_controller import UtilityController
from scripts.vad_research.train_roberta_vad_p2 import UnlabeledCollator
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed


def main():
    set_seed(0)
    device = torch.device('cuda')
    data = REPO.parent/'data'/'emobank_processed'/'lb500_s0'
    labeled = read_gold(data/'train_lb.parquet', expected_n=500)
    unlabeled = read_unlabeled(data/'train_ulb.parquet', labeled_ids=labeled['id'])
    pretrained = REPO.parent/'pretrained'/'roberta-base'
    tokenizer = AutoTokenizer.from_pretrained(str(pretrained), local_files_only=True, use_fast=True)
    meta = DataLoader(GoldData(labeled.iloc[16:32]), batch_size=16,
                      collate_fn=TextCollator(tokenizer, 128))
    unlabeled_loader = DataLoader(UnlabeledData(unlabeled.iloc[:64]), batch_size=64,
                                  collate_fn=UnlabeledCollator(tokenizer, 128))
    meta_tokens, meta_targets, meta_ids = next(iter(meta))
    unlabeled_tokens, unlabeled_ids = next(iter(unlabeled_loader))
    model = RobertaVADRegressor(str(pretrained), dropout=0.1, offline=True).to(device)
    checkpoint = torch.load(REPO/'saved_models'/'vad_research'/'p1_roberta_lb500_s0'/'model_best.pth',
                            map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    uncertainty = VADUncertainty().to(device)
    meta_tokens, meta_targets = move(meta_tokens, device), meta_targets.to(device)
    unlabeled_tokens = move(unlabeled_tokens, device)
    with torch.no_grad():
        model.eval()
        weak = model(**unlabeled_tokens).detach()
        model.train()
        meta_features = pooled_features(model, meta_tokens)
    strong = model(**unlabeled_tokens)
    logvar = uncertainty(strong - weak, strong)
    losses = per_dimension_unlabeled(strong, weak, logvar.detach())
    results = {}
    for eta in (5e-6, 5e-5, 5e-4):
        probe = virtual_utility_probe(model.head, losses, meta_features, meta_targets,
                                      eta, include_float32=True)
        results[str(eta)] = {
            'parameter_norm_before': probe['parameter_norm'],
            'parameter_norm_delta': probe['virtual_delta_norm'].tolist(),
            'relative_parameter_change': probe['relative_virtual_change'].tolist(),
            'float32_M': probe['float32_matrix'].tolist(),
            'float64_M': probe['raw_matrix'].tolist(),
            'first_order_M': probe['first_order_matrix'].tolist(),
            'cosine': probe['normalized_matrix'].tolist(),
        }
    base = virtual_utility_probe(model.head, losses, meta_features, meta_targets, 5e-6)
    first = base['first_order_matrix']
    raw = base['raw_matrix']
    significant = first.abs() > first.abs().max() * 0.05
    results['comparison'] = {
        'float64_first_order_max_abs_error': float((raw - first).abs().max()),
        'float64_first_order_max_relative_error_on_significant': float(
            ((raw - first).abs()[significant] / first.abs()[significant]).max()),
        'sign_stable_5e-6_to_5e-5': bool(torch.equal(
            torch.sign(raw[significant]),
            torch.sign(torch.tensor(results[str(5e-5)]['float64_M'], device=device)[significant]))),
        'float32_zero_count_5e-6': int((torch.tensor(results[str(5e-6)]['float32_M']) == 0).sum()),
        'diagonal_weights': UtilityController('diagonal', momentum=0).update(
            base['normalized_matrix']).tolist(),
        'crossdim_weights': UtilityController('crossdim', momentum=0).update(
            base['normalized_matrix']).tolist(),
    }
    print(json.dumps({'source': 'P1 checkpoint; fixed seed0 TRAIN batches only',
                      'meta_count': len(meta_ids), 'unlabeled_count': len(unlabeled_ids),
                      'results': results}, indent=2))


if __name__ == '__main__':
    main()
