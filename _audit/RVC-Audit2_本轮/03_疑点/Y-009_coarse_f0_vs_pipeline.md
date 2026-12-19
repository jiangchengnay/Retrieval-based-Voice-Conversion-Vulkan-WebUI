# Y-009: coarse_f0(0)=1 vs pipeline f0_to_coarse(0)=0 —— 两处不同语义（非缺陷）

现象：
- runtime/train/extract_f0.py FeatureInput.coarse_f0(0) = **1**（clamp [1,255]，assert min>=1）。
- runtime/pipeline.py get_f0 / dsp.f0.f0_to_coarse(0) = **0**（无声帧保留 0）。

判定：**非缺陷**。
- 训练侧（extract_f0）在 coarse 前先对 uv 帧 np.interp 线性插值（L204-208），
  故 0 从不进入 coarse_f0（真实路径 f0 全 >0）；其 [1,255] clamp 与 assert 自洽。
- 推理侧（pipeline）保留 0 表示无声帧，供 vits pitch 嵌入的 0 槽。
- 两者服务不同阶段（训练特征落盘 vs 推理 pitch 引导），语义差异是设计选择，
  与上游 RVC 一致（train extract_f0 vs infer get_f0 本就不同）。

已用 sandbox/probe_coarse.py 确认各边界值行为符合各自 clamp 语义。
