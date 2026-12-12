#!/usr/bin/env python3
"""Write technical notes from frozen code, unit configs and archived metrics."""
import csv
import json
from pathlib import Path

ROOT=Path('/root/autodl-tmp/rankup_project')
E=ROOT/'01_EmoBank'
R=ROOT/'04_Shared/repositories/wq_m1'
D=R/'docs/emobank'
M=D/'methods'; A=D/'ablations'; Q=R/'docs/research'; O=R/'reports/emobank'
for p in (D,M,A,Q): p.mkdir(parents=True,exist_ok=True)

def rows(name):
 with (O/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
hist=rows('historical_main_24.csv')
hist_mech=rows('historical_mechanism_15.csv')
ext=rows('historical_extension_3.csv')
current=rows('main_comparison.csv')
ledger=rows('experiment_ledger.csv')
def write(path,text):
 if path.exists() and '<!-- MANUAL_DOC:' in path.read_text(encoding='utf-8'):
  print('skip manual doc',path); return
 path.write_text(text.strip()+'\n',encoding='utf-8')
def cfg(group,key):
 for r in ledger:
  if r['group']==group and r['model']==key and r['status']=='complete':
   x=json.loads(Path(r['result_path']).read_text())
   c=x.get('config')
   if not isinstance(c,dict):
    c={k:x[k] for k in ('steps','batch_size','lr','weight_decay','wd','layer_decay','lambda_u','lam','readout_steps','readout_lr','readout_wd','ema_decay','cons_weight','warmup') if k in x}
   return c,r
 return {},{}
def score(table,key):
 out=['| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |','|---:|---:|---:|---|']
 for b in ('250','500','1000'):
  x=next((r for r in table if r['model']==key and r['budget']==b),None)
  if not x:continue
  status='15/15 当前可重算' if any(c['model']==key and c['budget']==b for c in current) or key in ('hu','ths','hdtd','pce') else '历史结果；当前 14/15'
  out.append(f"| {b} | {float(x['mae_mean']):.6f} ± {float(x['mae_sd']):.6f} | {float(x['ccc_mean']):.6f} ± {float(x['ccc_sd']):.6f} | {status} |")
 return '\n'.join(out)

source={
 'supervised_mlp':('src/baselines/train_m1_clean.py','--arm off','本地有监督 MLP 回归基线；不对应独立外部论文。'),
 'aan':('src/external/aan_pairwise.py','','正式 45 个 AAN 单元为 pairwise word2vec 适配（非 RoBERTa）；src/baselines/train_aan.py 是未用于正式结果的 RoBERTa 重实现。私有/共享注意力与梯度反转判别器的三维 RoBERTa+UVR 重实现。原论文：Zhu et al., ACL 2019, https://aclanthology.org/P19-1045/；参考公开 notebook：https://github.com/sriyash421/Adversarial-Attention。该 notebook 不完整，本实现不是作者官方代码。'),
 'mean_teacher':('src/matched/train_mean_teacher.py','','EMA 教师及一致性损失的 RoBERTa 三维回归适配。原方法：Tarvainen & Valpola, NeurIPS 2017, https://arxiv.org/abs/1703.01780'),
 'rankup_rda_uvr':('src/matched/train_rankuprda_uvr.py','','辅助排序分类与回归分布对齐的适配。原论文：Huang et al., NeurIPS 2024, https://proceedings.nips.cc/paper_files/paper/2024/hash/c26a8494fe31695db965ae8b7244b7c1-Abstract-Conference.html；官方代码：https://github.com/pm25/semi-supervised-regression'),
 'hpl_uvr':('src/baselines/train_hpl.py','','异方差伪标签路线的本地适配。原论文：Sun et al., NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/hash/30a129d6b8e4229d1ed6d90a65ee1a76-Abstract-Conference.html；官方代码：https://github.com/sxq11/Heteroscedastic-Pseudo-Labels'),
 'ssr_rcus_uvr':('src/matched/train_rcus_uvr.py','','邻近无标签样本排序关系的本地适配。原论文：AAAI 2026, https://ojs.aaai.org/index.php/AAAI/article/download/39487/43448；官方代码：https://github.com/changchunli/SSR-RCUS'),
 'hs':('src/baselines/train_hist.py','--arm hs','直方图监督学生基线；本项目内部机制对照。'),
 'hdtm':('src/hdtm/train_hdt.py','--arm hdtm','四分布教师融合后的连续伪目标转高斯分布监督；本项目第一创新点。'),
}
names={'supervised_mlp':'Supervised-MLP','aan':'AAN','mean_teacher':'Mean Teacher','rankup_rda_uvr':'RankUp+RDA-UVR',
       'hpl_uvr':'HPL-UVR','ssr_rcus_uvr':'SSR-RCUS-UVR','hs':'H-S','hdtm':'HDT-M'}
implementation={
 'supervised_mlp':'RoBERTa 编码器加三维回归头；有标签 L1，Readout 也为 L1。正式 off arm 不使用无标签损失。',
 'aan':'RoBERTa 编码器、每维私有注意力、共享注意力、三维回归头及梯度反转判别器；有标签 L1 加辅助维度分类交叉熵，权重取逐单元 config 的 aux_weight。',
 'mean_teacher':'RoBERTa 三维回归学生；EMA 权重教师提供一致性目标。有标签 L1 加 warmup 后的无标签 MSE，cons_weight、ema_decay、warmup 取逐单元 config。',
 'rankup_rda_uvr':'RoBERTa 回归头与辅助排序分类；有标签 L1 加排序分类交叉熵和经 RDA 修正的无标签回归 MSE，权重与阈值取逐单元 config。',
 'hpl_uvr':'RoBERTa 回归器与不确定性学习器；内层有标签 MSE、无标签异方差一致性项，外层不确定性损失由源码的双层更新实现，Readout 用 L1。',
 'ssr_rcus_uvr':'RoBERTa 回归头与邻近样本排序辅助头；有标签 L1 加有标签/无标签排序项，权重与 cutoff 取逐单元 config。',
 'hs':'UVR 初始化的 RoBERTa、3×20 直方图头；标签高斯分布交叉熵，修正解码。',
 'hdtm':'UVR 初始化的 RoBERTa、3×20 直方图头；标签高斯交叉熵与四教师融合连续值重构的高斯伪目标交叉熵相加，无标签系数来自 lam。',
}
for key,name in names.items():
 src,arm,description=source[key]
 conf,unit=cfg('main',key)
 safe={k:v for k,v in conf.items() if k not in ('out_dir','device')}
 text=f'''# {name}

## 来源与适配

{description}

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `{src}`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

{implementation[key]}

## 实际冻结配置

以下配置取自现存单元 `{unit.get('result_path','')}` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{json.dumps(safe,ensure_ascii=False,indent=2)}
```

入口参数检查：`python {src} --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/{key}/lb{{budget}}/seed{{seed}}/fold{{fold}}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

{score(hist,key)}

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

{('250 标签 seed0/fold0 原始结果、OOF 和权重已丢失，保留历史汇总；如需完整重算，只允许标记为恢复重训。' if key in ('supervised_mlp','ssr_rcus_uvr') else '具体权重可用性按资产清单逐单元检查。')}
{('HPL-UVR 的 250/500 共 30 个本机 checkpoint 缺失，虽有 OOF 和结果，也不能声称可直接推理。' if key=='hpl_uvr' else '')}
{('AAN 没有独立 Base 指标。' if key=='aan' else '')}
'''
 write(M/(key+'.md'),text)

write(Q/'RESEARCH_OVERVIEW.md','''# EmoBank 研究总览

任务为文本连续 Valence、Arousal、Dominance 三维回归，第一创新点冻结为 HDT-M。本文档仅归档已完成的第一数据集，第二、第三创新点尚未开展。第二数据集工作暂停。

正式主对比为 Supervised-MLP、AAN、Mean Teacher、RankUp+RDA-UVR、HPL-UVR、SSR-RCUS-UVR、H-S、HDT-M。H-U、T-HS、HDT-D 为额外机制对照；P-CE 为扩展。SRV-SLSTM 和 GaussianMatch 保存在历史，不纳入正式八模型。

当前 540 个目标单元中有 538 个有效；两处误删见 `LIMITATIONS_AND_GAPS.md`。方法决策和历史研究记录保留在已有 `docs/`、`05_History/`，没有重写为论文正文。三个创新点的后两项尚无冻结实现，本归档不替其定义方法。''')

write(Q/'HDTM_METHOD.md','''# HDT-M 冻结实现

源码：`src/hdtm/train_hdt.py`、`src/hdtm/hist_loss.py`、`src/hdtm/make_fused_fold.py`、`src/hdtm/train_teacher_hist.py` 和 `src/hdtm/budget_protocol.py`。

文本用 `roberta-base-uvr-clean` 初始化的编码器，按 attention mask 均值池化，经过 dropout、线性层、GELU、线性层，得到每维 20 个直方图 logits。标签 y∈[0,1] 转为标准差 1/20 的高斯 bin mass，边界用 -y 与 2-y 反射并归一化。监督损失是目标分布与 log-softmax 的交叉熵：L_s=−mean Σ_k t_k(y) log p_k。

四个分布教师逐预算、seed、fold 对固定 6000 无标签 ID 生成 `u_probs` 和 `u_pred`。融合先对四份 `u_probs` 求平均、归一化，再用 bin 中心期望及由构造本身产生的逆 LUT 修正解码，得到连续 `u_value`；同时保存四位教师 `u_pred` 的数值均值供诊断。融合前逐个核对 ID 顺序、形状、有限性及概率归一化。

HDT-M 对融合的连续 `u_value` 再构造高斯分布，以该分布作为无标签目标；HDT-D 直接用融合概率分布。总损失 `L=L_s+0.25 L_u`。两者使用相同编码器、头、有标签损失、3200 主训练步和 96 步 Readout。Base 与 Readout 输出在逐单元 `result.json` 和 OOF 中；推理用 `decode_corrected`。以上是冻结代码的实现定义，效果证据在 `EXPERIMENT_RESULTS.md`。''')

write(Q/'DATASET_PROTOCOL.md','''# EmoBank 数据与隔离协议

原始 EmoBank 10062 条；清洗后有标签候选 1860 条、固定无标签池 6000 条，合计有效文本组 7860。预算为 250、500、1000，每预算 3 seeds × 5 folds。清洗冻结文件在服务器 `01_EmoBank/data/emobank_protocol_v2_clean`，预算文件 SHA256 在 `manifests/emobank/reproducibility_manifest.json`。标签归一到 [0,1]；报告 MAE 乘 4 还原原量纲。

`src/hdtm/budget_protocol.py` 冻结每折外层留出、训练 ID 和无标签 ID，并在评价时校验 OOF ID 与外层留出完全相同。无标签池、教师预测和融合目标使用相同冻结 ID 顺序；教师融合入口会检查这一点。TEST 不参与当前模型选择。旧协议只作为历史归档，新协议为 `emobank_protocol_v2_clean`。具体清洗和去重算法以现有 `tools/` 中生成脚本与冻结文件为准；本轮未重新生成数据。''')

write(Q/'UVR_INITIALIZATION.md','''# UVR 初始化

正式初始化位于服务器 `01_EmoBank/pretrained/roberta-base-uvr-clean`。其 `INIT_MANIFEST.json` 记录：基模型 RoBERTa-base；只用 6000 条无标签文本；unsupervised SimCSE NT-Xent；1 epoch、batch 64、学习率 3e-5、温度 0.05、最大长度 128、AdamW、weight decay 0.01、94 次更新、seed 20261105；未使用标签、DEV 或 TEST。`model.safetensors` 记录的 SHA256 为 `a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae800306c`，构建代码提交记录为 `3f9355bc246e053481f49c1f6ec4f723d2363e08`。源文件中 `src/hdtm/pretrain_vad_repr.py` 是 P-CE 扩展入口，不能误写成 UVR 构建脚本。

正式模型按各自训练代码加载这份 UVR。当前工作树尚未定位与上述提交匹配的 UVR 训练入口，因此不能提供已验证的重训命令；已有初始化权重可直接复用。''')

write(Q/'TEACHER_FRAMEWORK.md','''# 教师框架

分布教师训练入口 `src/hdtm/train_teacher_hist.py`，四教师逐预算、seed、fold 预测。融合入口 `src/hdtm/make_fused_fold.py` 对四份 3×20 概率取均值并修正解码。保留 180 份独立分布教师预测及 45 份融合产物；这些是预测文件，不是 180 份教师模型权重。逐折分布教师 checkpoint 尚未定位。点教师 500 标签逐折归档 60 份，250 标签权重缺口见资产清单。`POINT_TEACHER_RELATIONS.csv` 记录重复关系。本轮不修改教师输出。''')

write(Q/'BASELINE_METHODS.md','''# 正式八模型来源与实现

各模型的实际入口、冻结配置、权重和三预算结果见 `docs/emobank/methods/`。RankUp+RDA 与 SSR-RCUS 的论文和官方代码链接列于对应模型页；其余尚未核实的来源直接标记，不将本项目适配结果冒充官方结果。共同 RoBERTa/UVR 路径配置在 `src/wq_paths.py`。''')
write(Q/'ABLATION_DESIGN.md','''# 机制对照与扩展设计

H-S、H-U、T-HS、HDT-D、HDT-M 共 225 单元；H-S、HDT-M 已在主对比内，额外 135 单元是 H-U、T-HS、HDT-D。P-CE 的 45 单元单独列为扩展。各模型说明和结果位于 `docs/emobank/ablations/` 与 `reports/emobank/ablation_results.csv`。多处机制同时改变的对照不能解释为严格单组件因果消融。''')
write(Q/'EXPERIMENT_PROTOCOL.md','''# 冻结实验协议

三个预算 250/500/1000；每预算 3 seeds × 5 folds。指标为 MAE、CCC、Pearson、SRCC、R²，先合并每个 seed 的五折 OOF，再对三个 seed 取均值和样本标准差。MAE 将 [0,1] 误差乘 4。大部分训练主阶段为 3200 步、batch 16，Readout 为 96 步、学习率 5e-6；SSR-RCUS-UVR 的 batch 8。实际逐折超参数保存在 `result.json` 的 `config`，`training_cost.csv` 摘录现有配置。方法专属权重与 warmup 不同，不宣称严格等算力。''')

summary=['# 正式实验结果','', '依据：`reports/emobank/main_comparison.csv`（当前 22 个完整模型×预算组合）、`historical_main_24.csv`（原始完整运行时 24 条）、`seed_results.csv` 和 `fold_results.csv`。','', '两个误删单元使 250 标签的 Supervised-MLP 与 SSR-RCUS-UVR 当前只有 14/15；其历史 3-seed 汇总只在历史表中。', '', '| 模型 | 250 MAE | 500 MAE | 1000 MAE |','|---|---:|---:|---:|']
for key,name in names.items():
 vals=[]
 for b in ('250','500','1000'):
  x=next(r for r in hist if r['model']==key and r['budget']==b)
  vals.append(f"{float(x['mae_mean']):.6f}")
 summary.append('| '+name+' | '+' | '.join(vals)+' |')
summary += ['', 'HDT-M 在 250/500 主对比中最低 MAE；1000 标签 HPL-UVR 低于 HDT-M。HDT-M 三预算均低于 H-S。内部变体在部分预算更低。没有正式统计检验，不作显著性结论。V/A/D 和其他指标见 CSV 原精度。']
write(Q/'EXPERIMENT_RESULTS.md','\n'.join(summary))

write(Q/'REPRODUCIBILITY.md','''# EmoBank 复现操作

进入服务器正式仓库：`cd /root/autodl-tmp/rankup_project/04_Shared/repositories/wq_m1`。环境为 `/root/autodl-tmp/rankup_project/04_Shared/environments/envs/rankup/bin/python`，冻结依赖见 `env/requirements-rankup.txt` 和 `requirements.txt`。设定 `export SSR_ASSETS=/root/autodl-tmp/rankup_project/01_EmoBank; export WQ_DATASET=emobank`。

CPU 指标复核入口：`OMP_NUM_THREADS=1 /root/autodl-tmp/rankup_project/04_Shared/environments/envs/rankup/bin/python tools/archive_emobank.py`。它读取已有 OOF 和结果，不启动训练，并维护历史表与当前表的区分。逐模型训练参数先执行 `python <入口> --help`，对应入口见八模型文档；正式命令必须带冻结预算、seed、fold 和原始目标路径。分布教师入口 `src/hdtm/train_teacher_hist.py`，融合入口 `src/hdtm/make_fused_fold.py`，HDT-M 学生入口 `src/hdtm/train_hdt.py --arm hdtm`，H-S/H-U 为 `src/baselines/train_hist.py --arm hs/hu`，T-HS 为 `src/baselines/train_m1_clean.py --arm raw`，HDT-D 为 `src/hdtm/train_hdt.py --arm hdtd`，P-CE 为 `src/hdtm/pretrain_vad_repr.py --mode pce`。GPU 命令本轮未运行。

现存权重可按 `experiment_ledger.csv` 的路径读取；OOF 可用归档脚本重算。误删两个单元不能从当前 OOF 重算，HPL 250/500 缺权重不能直接推理。现有部分旧脚本硬编码旧根目录，运行前必须核对 `src/wq_paths.py` 与 `SSR_ASSETS`，不得用旧路径覆盖正式资产。''')

write(Q/'ASSET_INVENTORY.md','''# 正式资产位置

第一台主机：`/root/autodl-tmp/rankup_project/01_EmoBank`。数据在 `data/emobank_protocol_v2_clean`，初始化在 `pretrained/roberta-base-uvr-clean`，正式实验通过 `experiments/{main,ablation,extension}` 逐单元逻辑路径访问。`manifests/emobank/ASSET_MANIFEST.csv` 的 `source_path` 是整理前历史位置，`logical_path` 是现用逻辑位置，`canonical_path` 是本轮解析到的真实位置，SHA256 沿用已生成的逐文件清单；6 个误删文件无现用位置。结果在服务器 `01_EmoBank/results` 和仓库 `reports/emobank`；仓库不存大型模型权重。

第二台主机 westb:18174 保存 250 标签消融及扩展的 60 单元权重，原位不动。250 标签冻结文件在两台主机 SHA256 一致。已知缺口见 `archive_gaps.csv`。''')
write(Q/'LIMITATIONS_AND_GAPS.md','''# 归档缺口与适用边界

原始 `supervised_mlp_b250_s0_f0` 和 `rcus_uvr_b250_s0_f0` 的权重、结果、OOF 均未找回；历史完整主表保留，当前仅 538/540 单元、22/24 主对比组合完整可重算。只可将这两个单元登记为后续恢复重训，不得冒充原始训练。

HPL-UVR 的 250/500 共 30 个本机权重缺失；分布教师逐折权重未定位；250 点教师权重有缺口；第二台主机保存的 250 消融/扩展权重未迁移；AAN 无独立 Base 指标。方法的专属 batch 和损失不同，GPU 端到端未重新验证。精确记录见 `reports/emobank/archive_gaps.csv`。''')

write(A/'overview.md','''# 机制对照与 P-CE 扩展

正式机制集合：H-S、H-U、T-HS、HDT-D、HDT-M。H-S 和 HDT-M 的方法说明见 `docs/emobank/methods/`。H-U、T-HS、HDT-D 各 45 单元，P-CE 扩展 45 单元。三个预算的历史结果见 `reports/emobank/historical_mechanism_15.csv` 和 `historical_extension_3.csv`；当前逐单元证据见 `experiment_ledger.csv`。这些对照的改变不全是单一组件。''')
for key,name,entry,change in [
 ('hu','H-U','src/baselines/train_hist.py --arm hu','H-S 学生保留直方图头，改变无标签目标使用方式。'),
 ('ths','T-HS','src/baselines/train_m1_clean.py --arm raw','使用点教师与不同学生监督路径；相对 HDT-M 不止一处因素改变。'),
 ('hdtd','HDT-D','src/hdtm/train_hdt.py --arm hdtd','保留四分布教师融合，直接使用融合 3×20 概率监督，而非 HDT-M 的连续伪目标再高斯重构。'),
 ('pce','P-CE','src/hdtm/pretrain_vad_repr.py --mode pce','预训练/初始化扩展，不能当作单组件移除消融。')]:
 table=ext if key=='pce' else hist_mech
 write(A/(key+'.md'),f'''# {name}\n\n{change}\n\n冻结入口：`{entry}`。未改的因素和精确损失系数以该入口、逐单元 `result.json` 为准；不能把跨教师、目标、初始化的差异归因为单一机制。\n\n{score(table,key)}\n\n所有指标原精度见 `reports/emobank/{'historical_extension_3.csv' if key=='pce' else 'historical_mechanism_15.csv'}`。''')

print('docs',len(list(D.rglob('*.md')))+len(list(Q.glob('*.md'))))
