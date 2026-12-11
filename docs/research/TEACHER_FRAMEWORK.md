# 教师框架

分布教师训练入口 `src/hdtm/train_teacher_hist.py`，四教师逐预算、seed、fold 预测。融合入口 `src/hdtm/make_fused_fold.py` 对四份 3×20 概率取均值并修正解码。保留 180 份独立分布教师预测及 45 份融合产物；这些是预测文件，不是 180 份教师模型权重。逐折分布教师 checkpoint 尚未定位。点教师 500 标签逐折归档 60 份，250 标签权重缺口见资产清单。`POINT_TEACHER_RELATIONS.csv` 记录重复关系。本轮不修改教师输出。
