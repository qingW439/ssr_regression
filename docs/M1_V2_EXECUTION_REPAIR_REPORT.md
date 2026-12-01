# M1_V2_EXECUTION_REPAIR_REPORT

日期：2026-12-01
基线：`research/m1-paper-gate` / `3da6c78`
代码提交：`5383259` — `fix: executable v2 CPU gate (lazy semilearn, H-U targets, rankup checkpoint, queue)`
范围：仅 CPU 修复与验收；**未启动 UVR、smoke 或任何 GPU 训练**。

## 1. 修改文件

| 文件 | 修改 |
|---|---|
| `semilearn/__init__.py` | 三级 lazy；`get_dataset/get_data_loader/get_net_builder/get_algorithm/split_ssl_data` 改为调用时加载；`BasicDataset` 懒加载 |
| `semilearn/datasets/__init__.py` | CV/NLP/audio/samplers 全部改为属性懒加载 |
| `semilearn/datasets/nlp_datasets/__init__.py` | Yelp/Amazon/get_nlp_dataset 懒加载 |
| `tools/run_v2_500_matched.sh` | 删除 `/usr/bin/time`，改用 `SECONDS`；加入 raw P-CE、raw HDT-D、uvr HDT-D；线程/内存环境变量 |
| `scripts/vad_research/train_rankup3d_oof.py` | 强制 CUDA；删除 P1 与训练中周期 holdout 评价；只在结束时评价一次；保存 `checkpoint.pth` |
| `src/baselines/train_hist.py` | H-U 默认读取 `P.hu_target_path`；校验 fused/target metadata、u_ids、shape、范围 |
| `src/hdtm/make_fused_fold.py` | 不变（四教师均值来源已由 fused 的 `u_value_mean` 提供） |
| `src/hdtm/dataset_protocol_v2.py` | 新增 `hu_target_path` |
| `src/hdtm/budget_protocol.py` | 暴露 `hu_target_path` |
| `src/hdtm/initialization.py` | `sha_file` 分块 `posix_fadvise(DONTNEED)`，避免 500 MB 权重哈希撑爆 2 GiB cgroup |
| `tools/make_hu_targets.py` | 新增 H-U target 生成器（仅用 `u_value_mean`） |
| `tools/lb250_status.py` | RankUp checkpoint/meta 校验；H-U target 校验；RankUp 正式配置校验 |
| `tools/test_hu_target.py` | H-U 单元测试 |
| `tools/test_rankup_artifact.py` | RankUp checkpoint/OOF/meta 验收测试 |
| `tools/run_v2_smoke.sh`、`run_v2_execution.sh` | 加入受限内存线程环境 |

## 2. 导入内存对比

| 场景 | 修改前 | 修改后 |
|---|---|---|
| `import semilearn` | **SIGKILL rc=137（>2 GiB）** | 7.7 MB |
| `from semilearn.datasets.nlp_datasets.emobank import ...` | 无法完成 | 433 MB |
| 四个训练入口模块全部导入 | 无法完成 | 648 MB |
| `from semilearn import get_dataset,...`（仅解析名称） | 不可用 | 7.7 MB |
| `semilearn.datasets` API 导入 | 不可用 | 575 MB |
| `get_nlp_dataset` 导入 | 不可用 | 372 MB |
| `BasicDataset` 导入 | 不可用 | 523 MB |

注意：`get_dataset/get_algorithm` 的实际**调用**仍会按需加载对应后端；本次只保证导入/名称兼容。EmoBank 训练仅使用 `emobank` 适配器，不再触发 algorithms/CV/audio/Yelp/Amazon。

## 3. CPU 验收结果（2 GiB cgroup）

| 测试 | 结果 | 证据 |
|---|---|---|
| `compileall src scripts tools` | PASS | rc=0 |
| `bash -n run_v2_*.sh` | PASS | 无错误 |
| 轻量 `import semilearn` | PASS | 7.7 MB |
| EmoBank adapter 导入 | PASS | 433 MB |
| 原 API 名称兼容 | PASS | 7.7 MB |
| `verify_protocol_v2.py` | **15/15 PASS** | `uvr_v2_status=BLOCKED`，数据哈希/隔离/TEST 未访问全部通过 |
| `test_v2_cpu_e2e.py` | **PASS** | teacher/hs/hdtm/hdtd/pce/rankup 前向+反向，400/100/6000 |
| H-U target 单元测试 | **PASS** | 6000×3，u_ids 顺序、fused/teacher/init metadata、篡改拒绝 |
| RankUp checkpoint/OOF 验收 | **PASS** | 正常接受；篡改 budget 与缺失 checkpoint 被拒绝 |
| 500 队列参数检查 | PASS | `for arm in hs hdtm hdtd`；PCE 在 raw/uvr 两个 init 下均执行；无 `/usr/bin/time` |

为在 2 GiB 下稳定运行，验收命令使用：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=1
```

## 4. H-U target

- 生成器：`tools/make_hu_targets.py`
- 来源：**四教师融合的 `u_value_mean`**，不是单个教师，也不是旧 V1 target。
- 写入：`u_ids`、`target_raw`（6000×3，归一化 [0,1]）、`fused_sha256`、`teacher_sha256`（4 个）、`init_sha256`、`meta`。
- `train_hist.py` 校验 fused metadata、target metadata、u_ids 顺序、shape、有限性、范围和 init/fused/teacher 哈希。
- 单元测试通过；篡改 fused SHA 会被 `lb250_status.check_hu_target` 拒绝。

## 5. RankUp-3D

- `--device cpu` 或 CUDA 不可用时直接 `SystemExit`，无 CPU 回退。
- 删除 P1 结束时的 holdout 评价和训练中每 32 步的 holdout 评价；只在训练结束后 `predict` 一次。
- 保存 `checkpoint.pth`（model state + protocol metadata + budget/seed/fold/init/steps）。
- `lb250_status.py` 校验 checkpoint 存在、model/meta、budget/seed/fold、init SHA，并继续校验 OOF 与 metrics 一致性。
- 训练步数、损失权重、RankUp 结构未改。

## 6. HPL / RCUS 准入

详见 `docs/M1_V2_HPL_RCUS_ADMISSION.md`：

| 方法 | 适用性 | 是否需改结构 | 判定 |
|---|---|---|---|
| HPL | 三维连续回归适用；弱/强一致性 + 异方差不确定性 | 否 | ADMISSIBLE_CONDITIONAL |
| RCUS | 三维排序/不确定性适用 | 否 | ADMISSIBLE_CONDITIONAL |

两者仍需 v2 工程移植（init/BudgetProtocol/metadata/输出命名空间），当前仍硬编码已删除的旧 UVR，**未移植、未运行**。

## 7. 仍然存在的阻塞

1. **GPU 缺失**：`/dev/nvidia0` 不存在，`torch.cuda.is_available()==False`；UVR、smoke、500 匹配均不能启动。
2. **cgroup 2 GiB**：CPU 侧通过 lazy import、线程限制和 `fadvise` 已能运行；真实训练（500 MB 模型 + 优化器 + 数据）仍建议 ≥8 GiB，当前限制未解决。
3. **UVR-v2 未训练**：`pretrained/roberta-base-uvr-v2` 不存在；所有 `uvr_v2` 分支按设计拒绝启动。
4. **HPL/RCUS 未移植**：只完成准入审计。

## 8. 是否具备启动 UVR-v2 条件

**CPU 侧：具备。** 所有 CPU 验收通过，代码可以导入，H-U/RankUp/队列逻辑已修复。

**GPU 侧：不具备。** GPU 设备缺失；本次未启动 UVR。恢复 GPU 后按：

```bash
python tools/train_uvr_v2.py
bash tools/run_v2_smoke.sh
bash tools/run_v2_500_matched.sh
```

状态：`CPU_READY`，`GPU_BLOCKED`。GPU 缺失未被标记为已解决。
