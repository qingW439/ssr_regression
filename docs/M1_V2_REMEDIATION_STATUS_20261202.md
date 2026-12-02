# M1 V2 接口整改核验（2026-12-02）

#p=Path('/root/autodl-tmp/rankup_project/release_upload_staging')**MAINTENANCE；正式 .git .gitignore CHANGELOG.md LICENSE M1_V3_CPU_EXECUTION.md M1_V3_LITERATURE_BOUNDARY.md M1_V3_METHOD_DESIGN.md README.md abl_metrics.sh abl_raw_summary.sh alpha_s0_summary.sh alpha_summary.sh archive check_eval_mode.py clean_disk.sh config configs diag_knn.py diag_knn_a04_s0.txt diag_knn_a04_s1.txt diag_knn_a04_s2.txt docs eval.py eval_test.py experiments jacf_abl_summary.sh lc_metrics.sh make_model_only.py outputs p0_summary.sh repro_records requirements.txt rerun_budgets.sh results run_acldp_oof.sh run_agds.sh run_alpha_seeds.sh run_alpha_train.sh run_arcl_probe.sh run_diag3.sh run_jacf_ablation.sh run_jacf_ablation_seeds.sh run_jacf_fix.sh run_jacf_full.sh run_jacf_smoke.sh run_lb500_seeds.sh run_lcrankup_full.sh run_lcrankup_smoke.sh run_loss_ablation.sh run_oof_seeds12.sh run_p0_ablation.sh run_p0_budgets.sh run_phase1_queue.sh run_probe2.sh run_rankup5.sh run_rankup6.sh run_rankup_ablate.sh run_rankup_final_test.sh run_rankup_long.sh run_rankup_seeds.sh run_rankup_sweep.sh run_recipe_test.sh run_strong_base_m1.sh run_sup_recipe_oof.sh run_sweep1.sh run_sweep2.sh run_sweep3.sh run_sweep4.sh run_sweep5.sh run_test_eval.sh saved_models scripts semilearn setup_rankup.sh src summarize.py test_final.sh test_final_summary.sh test_stats.sh tests tests_m0 tests_m1 tests_m1_v3 tests_vad tools train.py train_p1_missing.sh visualization 
#p=Path(** 这份报告记录当前已通过的门槛和仍需完成的工作，不作为'/root/autodl-tmp/rankup_project/release_upload_staging')


## 停机与产物保护

- `m1_v2_final/SUPERVISOR_STOP` 存在；Supervisor 和正式 runner 均未运行，GPU 子进程已退出，`gpu0.lock` 可获取。Supervisor 状态现为 `MAINTENANCE / STOPPED / PAUSED`，原状态备份为 `SUPERVISOR_STATE.pre_remediation_20261202.json`。
- Supervisor 启动入口和两个正式 runner 的 `--execute` 均受 STOP 标记阻断；实测拒绝启动。未删除已有结果、权重、OOF、教师/融合缓存、日志或状态文件。
- 独立 worktree：`/root/autodl-tmp/rankup_project/ssr_v2_interface_audit`；工程修复从该 worktree 提交并合并到主工作区。

## 四层验证

1. **协议与静态路径**：冻结数据 `HASHES.json` 记录的 69/69 个文件 SHA256、大小一致；90 单元生成 1170 个独立阶段路径，冲突 0。`INTERFACE_AUDIT.json` 为 PASS。
2. **CPU 函数调用**：`test_v2_cpu_e2e.py` PASS，覆盖教师、H-S、HDT-M、HDT-D、P-CE、RankUp 的读数、前反向与初始化拒绝；H-U 目标专项函数测试 PASS。CPU 结果不计入论文。
3. **真实调度循环 dry-run 与故障注入**：`test_v2_dispatch_matrix.py` 用真实 90 单元循环生成 1170 条隔离命令，计数与参数均匹配；H-U 的错误 budget/seed/fold/init、错误哈希、ID、形状和值被拒绝。对现存 21 个有效学生运行的 OOF 临时副本逐项篡改，6 种模型臂 21/21 均被拒绝。
4. **GPU 入口 smoke**：250/500/1000 × Raw/UVR-v2 共 6 组短流程全部 PASS，含教师、融合、H-U target、H-S、H-U、HDT-M、HDT-D、P-CE、RankUp。结果在 `_smoke_all/`，`SMOKE_RESULTS.json` 标明 `test_only=true`，不作为正式实验。

## 接口修复

- H-U 调度使用 `train_hist.py`，target 路径按预算、初始化、seed、fold 隔离。
- H-U target 必须校验实际数值等于四教师融合均值；H-U 结果必须校验真实 base/readout 权重、训练参数、目标路径和上游融合。正式 runner 对现存但无效的 target 直接停止，不按文件存在跳过，也不覆盖原产物。
- 现有产物审计扩展到教师、融合、target、P-CE 预训练和全部 6 臂，共 1170 个阶段。
- 此轮代码变动限于 `tools/` 和本报告；没有修改模型结构、损失、训练步数、学习率、优化器、数据划分或初始化协议。

## 已完成产物复用判定

`EXISTING_ARTIFACTS_AUDIT.json`：1170 个预期阶段中，**49 VALID、0 INVALID、1121 MISSING**。49 个有效阶段包含 21 个学生运行；2 个旧 H-U f0 结果在 `formal/quarantine/old_hu_path/`，标为 **REQUIRES_RERUN**，不复用。复用结论基于 metadata、实际配置、初始化/上游哈希、权重与 OOF 指标校验。

## 冻结与放行状态

`FINAL_CODE_SHA256.json` 记录主仓库 Git HEAD 和 21 个代码文件 SHA；`FINAL_CONFIG_SHA256.json` 记录执行 manifest、数据集 manifest 和 69 文件哈希清单的 SHA。`EXECUTION_MANIFEST.json` 固定 90 单元路径。

**尚未放行**：故障恢复在 90 单元全范围的实跑验证尚未完成；两个被隔离的 H-U f0 正式结果需按新路径重跑。当前指令禁止启动新的正式训练，因此 90 单元队列继续暂停。恢复前必须重新核对 Git HEAD、SHA、锁和上述门槛，不得直接移除 STOP 标记。
