# 正式资产位置

第一台主机：`/root/autodl-tmp/rankup_project/01_EmoBank`。数据在 `data/emobank_protocol_v2_clean`，初始化在 `pretrained/roberta-base-uvr-clean`，正式实验通过 `experiments/{main,ablation,extension}` 逐单元逻辑路径访问。`manifests/emobank/ASSET_MANIFEST.csv` 的 `source_path` 是整理前历史位置，`logical_path` 是现用逻辑位置，`canonical_path` 是本轮解析到的真实位置，SHA256 沿用已生成的逐文件清单；6 个误删文件无现用位置。结果在服务器 `01_EmoBank/results` 和仓库 `reports/emobank`；仓库不存大型模型权重。

第二台主机 westb:18174 保存 250 标签消融及扩展的 60 单元权重，原位不动。250 标签冻结文件在两台主机 SHA256 一致。已知缺口见 `archive_gaps.csv`。
