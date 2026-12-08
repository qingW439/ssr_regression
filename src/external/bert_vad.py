#!/usr/bin/env python3
"""Official RegressionBert structure, with a 3-D output and optional ARC head.

Copied behavior from pm25/semi-supervised-regression/semilearn/nets/bert/bert.py:
  BERT -> dropout on the full sequence -> mean over all tokens
       -> Linear(h,h) -> GELU -> Linear(h,out)
Only the final output dimension (1 -> 3) and an ARC 3x2 head are adapted.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO))
BERT = A / 'pretrained/bert_uncased_L-4_H-512_A-8'


class OfficialBertVAD(nn.Module):
    def __init__(self, out_dim=3, arc=True, drop=0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(str(BERT), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(BERT), local_files_only=True)
        self.dropout = nn.Dropout(p=drop, inplace=False)
        h = self.config.hidden_size
        self.num_features = h
        self.regressor = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, out_dim))
        self.arc = nn.Linear(h, 3 * 2) if arc else None

    def forward(self, ids, mask):
        out = self.model(input_ids=ids, attention_mask=mask, return_dict=True)
        last = out.last_hidden_state
        pooled = torch.mean(self.dropout(last), 1)
        pred = self.regressor(pooled)
        arc = self.arc(pooled).view(-1, 3, 2) if self.arc is not None else None
        return pred, pooled, arc
