# 归档缺口与适用边界

原始 `supervised_mlp_b250_s0_f0` 和 `rcus_uvr_b250_s0_f0` 的权重、结果、OOF 均未找回；历史完整主表保留，当前仅 538/540 单元、22/24 主对比组合完整可重算。只可将这两个单元登记为后续恢复重训，不得冒充原始训练。

HPL-UVR 的 250/500 共 30 个本机权重缺失；分布教师逐折权重未定位；250 点教师权重有缺口；第二台主机保存的 250 消融/扩展权重未迁移；AAN 无独立 Base 指标。方法的专属 batch 和损失不同，GPU 端到端未重新验证。精确记录见 `reports/emobank/archive_gaps.csv`。


Training duration and parameter counts are not recorded in the available per-unit result.json files. training_cost.csv retains observed steps, batch size and learning rate; cost fields are intentionally empty.
