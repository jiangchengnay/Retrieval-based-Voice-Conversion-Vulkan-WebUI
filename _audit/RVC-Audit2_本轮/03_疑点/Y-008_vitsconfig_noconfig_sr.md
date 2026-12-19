# Y-008: VitsConfig 无 config 时默认 48k，40k/32k 纯权重被误判

现象（sandbox/probe_sr.py）：
- f0G40k.pth（40k 模型，无 config）VitsConfig(w, None) → rates=[12,10,2,2] upp=480 sr=48000
  （正确 40k 应为 rates=[10,10,2,2] upp=400）。
- 显式传 sr=40000 时正确推出 rates=[10,10,2,2] upp=400。

判定：**非缺陷**（上游 RVC 同行为 + 代码已文档化）。
- vits.py L207-208 明确注释"无 config：48k 为默认（40k/32k 纯权重无法区分，需显式 sr 覆盖）"。
- 上游 RVC 同样在无 config 时按 48k 推断。
- 显式 sr 路径（probe_sr.py）全部 OK。

f0D48k.pth 无 enc_p（是判别器）→ KeyError，非合法生成器模型，预期行为。
