# EmoBank 复现操作

进入服务器正式仓库：`cd /root/autodl-tmp/rankup_project/01_EmoBank/code/ssr_compare`。环境为 `/root/autodl-tmp/rankup_project/04_Shared/environments/envs/rankup/bin/python`，冻结依赖见 `env/requirements-rankup.txt` 和 `requirements.txt`。设定 `export SSR_ASSETS=/root/autodl-tmp/rankup_project/01_EmoBank; export WQ_DATASET=emobank`。

CPU 指标复核入口：`OMP_NUM_THREADS=1 /root/autodl-tmp/rankup_project/04_Shared/environments/envs/rankup/bin/python tools/archive_emobank.py`。它读取已有 OOF 和结果，不启动训练，并维护历史表与当前表的区分。逐模型训练参数先执行 `python <入口> --help`，对应入口见八模型文档；正式命令必须带冻结预算、seed、fold 和原始目标路径。分布教师入口 `src/hdtm/train_teacher_hist.py`，融合入口 `src/hdtm/make_fused_fold.py`，HDT-M 学生入口 `src/hdtm/train_hdt.py --arm hdtm`，H-S/H-U 为 `src/baselines/train_hist.py --arm hs/hu`，T-HS 为 `src/baselines/train_m1_clean.py --arm raw`，HDT-D 为 `src/hdtm/train_hdt.py --arm hdtd`，P-CE 为 `src/hdtm/pretrain_vad_repr.py --mode pce`。GPU 命令本轮未运行。

现存权重可按 `experiment_ledger.csv` 的路径读取；OOF 可用归档脚本重算。误删两个单元不能从当前 OOF 重算，HPL 250/500 缺权重不能直接推理。现有部分旧脚本硬编码旧根目录，运行前必须核对 `src/wq_paths.py` 与 `SSR_ASSETS`，不得用旧路径覆盖正式资产。
