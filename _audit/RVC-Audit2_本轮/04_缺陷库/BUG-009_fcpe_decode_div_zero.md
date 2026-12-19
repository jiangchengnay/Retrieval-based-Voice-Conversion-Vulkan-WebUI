# BUG-009: FCPE _decode 局部加权平均除零 → NaN（仅直接调用可达）

- **严重度**: 轻微（边界；正常 infer 路径不可达）
- **模块**: runtime/models/fcpe.py : _decode (L326-328)
- **发现时间**: 2026-10-11

## 现象
_decode 的 local_argmax 分支：
    decoded = (ci_l * y_l).sum(-1) / y_l.sum(-1)
当 latent 在 9 个 local bin 上**全为 0** 时，分母 y_l.sum()=0 → 0/0 = NaN，
且 RuntimeWarning "invalid value encountered in divide"。NaN 随后经
f0 = 10*2^(decoded/1200) 传播为 NaN。

## 复现
脚本: sandbox/bug_fcpe_nan.py
    latent = np.zeros((1,5,360), float32)
    fc._decode(latent, "local_argmax", 0.006)  →  [[nan nan nan nan nan]]

## 可达性（关键）
正常 infer 路径**不可达**：latent 是 sigmoid 输出，只有输入精确 -inf 才得 0
（浮点下需 x < ~-745 才下溢）。实测 zeros/tiny(1e-8)/sine 音频 infer 全部无 NaN
（voiced=0 或正常）。故本缺陷仅对**直接调用 _decode**或极端权重可达。

## 预期依据
0/0 在 IEEE-754 下为 NaN，非预期值；torchfcpe 原实现同公式（上游亦无保护），
故属"上游继承的边缘"，非本移植引入。

## 备注
- 与上游行为一致（不偏离），仅记录为潜在边界。
- 若 f0 后续用于 coarse 量化（np.rint(NaN)→ 未定义/异常），理论风险。
