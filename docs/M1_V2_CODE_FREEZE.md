# M1_V2 Code Freeze

- Git HEAD：`3798550`
- 工作区：干净
- 冻结文件数：17（模型入口、数据/协议、状态、H-U、RankUp、调度、审计）
- SHA 清单：`m1_v2_final/FINAL_CODE_SHA256.json`
- 模型计算逻辑未修改；仅修复调度、路径、metadata、验收、GPU 守卫。
- H-U f0 旧结果已隔离，不参与正式表；恢复时按新 target 路径重跑。

## 未完成门槛

- 250/1000 smoke
- H-U f0 重跑
- 全预算故障注入
- 补充实验（E0、C-S/C-U、教师数量、Shuffle/Constant、Probe、PCE-3575、P-Mix、外部对比）尚未实现

结论：代码已冻结用于审计，但 **不允许启动正式矩阵**。
