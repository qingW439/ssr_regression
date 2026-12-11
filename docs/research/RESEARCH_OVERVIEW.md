# EmoBank 研究总览

任务为文本连续 Valence、Arousal、Dominance 三维回归，第一创新点冻结为 HDT-M。本文档仅归档已完成的第一数据集，第二、第三创新点尚未开展。第二数据集工作暂停。

正式主对比为 Supervised-MLP、AAN、Mean Teacher、RankUp+RDA-UVR、HPL-UVR、SSR-RCUS-UVR、H-S、HDT-M。H-U、T-HS、HDT-D 为额外机制对照；P-CE 为扩展。SRV-SLSTM 和 GaussianMatch 保存在历史，不纳入正式八模型。

当前 540 个目标单元中有 538 个有效；两处误删见 `LIMITATIONS_AND_GAPS.md`。方法决策和历史研究记录保留在已有 `docs/`、`05_History/`，没有重写为论文正文。三个创新点的后两项尚无冻结实现，本归档不替其定义方法。
