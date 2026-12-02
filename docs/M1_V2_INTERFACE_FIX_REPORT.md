# M1_V2 Interface Fix Report

HEAD：`3798550`

| 文件 | 修改 | 类型 |
|---|---|---|
| `tools/run_v2_formal_core.py` | H-S/H-U 使用 `train_hist.py`；HDT-M/HDT-D 使用 `train_hdt.py`；H-U 传 `--targets` | 调度 |
| `src/hdtm/dataset_protocol_v2.py` | `hu_target_path` 加入 seed/fold | 路径 |
| `src/hdtm/make_fused_fold.py` | 增加 repo root 到 `sys.path` | 导入 |
| `src/hdtm/budget_protocol.py` | 暴露 `hu_target_path` | 接口 |
| `src/baselines/train_hist.py` | H-U 默认 target 路径、metadata/顺序/shape/范围校验 | 接口/metadata |
| `tools/lb250_status.py` | H-U target、RankUp checkpoint、RankUp 正式配置校验 | 验收 |
| `tools/train_uvr_v2.py`、`run_v2_*.sh`、`run_v2_formal_core.py` | CUDA 守卫改用 `torch.cuda`，不依赖 `/dev/nvidia0` | 环境 |
| `tools/supervise_m1_v2.py` | 常驻监控、失败现场、代码漂移拦截、重试上限 | 监督 |
| `tools/audit_v2_interfaces.py` | 90 单元路径/身份/故障注入审计 | 测试 |
| `tools/audit_existing_v2.py` | 已有产物 VALID/INVALID/MISSING 审计 | 审计 |

未修改：模型结构、损失、目标分布、训练步数、batch、LR、优化器、数据划分、初始化定义、评价指标。

H-U 专项：fold/seed/budget/init/fused SHA/u_ids/NaN/shape 八类错误注入全部被拒绝。
