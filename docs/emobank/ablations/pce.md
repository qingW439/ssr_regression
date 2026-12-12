<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# P-CE

## 1. 研究问题
在融合连续值上先做编码器预训练，再初始化 HDT-M，能否改善低预算表现？

## 2. 改变了什么
在 6000 无标签文本上，用融合教师连续值做伪标签 CE 预训练编码器（只导出 encoder），再以该编码器初始化 HDT-M 学生。

## 3. 保持一致的部分
下游学生、四教师融合目标、标签损失、训练步数与 HDT-M 一致；P-CE 不改学生结构。

## 4. 教师与学生依赖
四分布教师融合后的连续 `u_value`（不是硬标签）；预训练不使用人工标签。

## 5. 训练配置
| 项目 | 值 |
|---|---|
| 预训练入口 | `src/hdtm/pretrain_vad_repr.py --mode pce` |
| epochs / batch | 1 / 16（6000 文本，375 updates） |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| 下游 | `src/hdtm/train_hdt.py --arm hdtm --encoder-init .../pce_s*_f*.pth` |
| lam / steps | 0.25 / 3200 |

## 6. 训练入口
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export SSR_ASSETS="$PROJECT/01_EmoBank"
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
cd "$PROJECT/04_Shared/repositories/wq_m1"
```

```bash
$PY src/hdtm/pretrain_vad_repr.py --mode pce --budget 500 --seed 0 --fold 0 \
  --fused "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/fused/B_s0_f0.npz" \
  --out "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/pretrain/pce_s0_f0.pth"
$PY src/hdtm/train_hdt.py --arm hdtm --budget 500 --seed 0 --fold 0 \
  --encoder-init "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/pretrain/pce_s0_f0.pth" \
  --fused "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/fused/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/pce_s0_f0"
```

## 7. 三预算结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.172268 ± 0.002431 | 0.393353 ± 0.031519 | 15/15 |
| 500 | 0.167884 ± 0.006259 | 0.478629 ± 0.036285 | 15/15 |
| 1000 | 0.169863 ± 0.002151 | 0.501114 ± 0.011115 | 15/15 |

原始精度见 `reports/emobank/extension_results.csv`。

## 8. 能支持的结论
支持“P-CE 是初始化扩展，在 500/1000 略优于 HDT-M”的描述；250 略差。

## 9. 不能支持的结论
P-CE 不是单组件移除消融；不能把差异归因于某一个教师或学生组件。

## 10. 与 HDT-M 的关系
P-CE 以 HDT-M 为下游，改变的是初始化，不是 HDT-M 的无标签目标或学生结构。
