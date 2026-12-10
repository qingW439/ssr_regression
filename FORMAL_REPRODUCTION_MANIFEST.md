# FORMAL REPRODUCTION MANIFEST — HDT-M 第一创新点

## 唯一权威资产
| 项 | 路径 |
|---|---|
| 新协议数据 | data/emobank_protocol_v2_clean |
| 正式 UVR | pretrained/roberta-base-uvr-clean |
| HDT-M 训练 | src/hdtm/train_hdt.py（--arm hdtm） |
| 分布教师 | src/hdtm/train_teacher_hist.py |
| 教师融合 | src/hdtm/make_fused_fold.py |
| H-S/H-U | src/baselines/train_hist.py（--arm hs / hu） |
| T-HS | src/baselines/train_m1_clean.py（--arm raw） |
| HDT-D | src/hdtm/train_hdt.py（--arm hdtd） |
| P-CE | src/hdtm/pretrain_vad_repr.py（--mode pce）→ train_hdt.py --arm hdtm |
| 外部模型 | src/external/*.py + tools/run_external_queue.py |
| 统一编码器 | src/matched/*（本分支） + src/baselines/train_m1_clean.py（--arm off） |
| 结果读取 | tools/external_results.py + tools/matched_results.py |
| 最终结果 | reports/formal/final_summary.csv / FINAL_REPORT.md |

## 统一编码器 60 单元运行配置
- 预算 500；3 seeds × 5 folds；每折 400 训练 + 100 外层评价；6000 无标签。
- 主训练 3200 步；batch 16（SSR-RCUS-UVR 为 8）；lr 1e-5；wd 5e-4；layer decay 0.75；dropout 0.1；max_len 128；clip 1.0。
- 共同 96 步 Readout：lr 5e-6，wd 0.01，L1。
- Train seed = 1000×seed + fold。
- Mean Teacher：EMA 0.99，cons 权重 0.1，warmup 1280，教师权重进入 Readout。
- RankUp+RDA-UVR：ARC 0.2 / ARC_ulb 1.0 / RDA 1.0 / cutoff 0.95 / RDA 间隔 1024 / warmup 1280。
- SSR-RCUS-UVR：arc_lb 0.05 / arc_ulb 1.0 / alpha 0.5 / cutoff 0.95。
- 队列：`tools/queue/run_matched_queue.sh` → 日志 `matched/logs/` → `tools/queue/finalize_matched.sh` 生成正式表。

## 复现级别
| 级别 | 需要 | 现状 |
|---|---|---|
| 一级 OOF 指标重算 | OOF + 数据身份 + 评价代码 | 完整（586 单元） |
| 二级 直接推理 | 最终权重 + 结构 + tokenizer + 评价数据 | 526/586 单元；60 个 250 内部单元仅 OOF |
| 三级 从初始化重训 | 数据 + 划分 + UVR + 教师 + 源码 + 配置 + seed | 源码/数据/教师已在；60 单元需 GPU |
| 四级 中间 checkpoint 续训 | 中间权重 | 仅部分单元 |

## 环境
见 `env/requirements-rankup.txt`；采集时环境：Python 3.10.22，torch 2.4.1+cu121，transformers 4.46.3。
