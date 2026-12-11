# UVR 初始化

正式初始化位于服务器 `01_EmoBank/pretrained/roberta-base-uvr-clean`。其 `INIT_MANIFEST.json` 记录：基模型 RoBERTa-base；只用 6000 条无标签文本；unsupervised SimCSE NT-Xent；1 epoch、batch 64、学习率 3e-5、温度 0.05、最大长度 128、AdamW、weight decay 0.01、94 次更新、seed 20261105；未使用标签、DEV 或 TEST。`model.safetensors` 记录的 SHA256 为 `a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae800306c`，构建代码提交记录为 `3f9355bc246e053481f49c1f6ec4f723d2363e08`。源文件中 `src/hdtm/pretrain_vad_repr.py` 是 P-CE 扩展入口，不能误写成 UVR 构建脚本。

正式模型按各自训练代码加载这份 UVR。当前工作树尚未定位与上述提交匹配的 UVR 训练入口，因此不能提供已验证的重训命令；已有初始化权重可直接复用。
