# Y-002（降级）：get_f0 在 f0 帧数 > p_len 时不截断，返回 p_len+1

现象：pipeline.get_f0(x, p_len) 当 raw f0 帧数 = ceil(len/hop) 大于 p_len=floor(len/window)
时返回多 1 帧（len=16001 → p_len=100, 返回 101）。
复现：sandbox/bug_f0_contract.py。

判定为**非缺陷**（降级）：
- 上游 RVC get_f0 同样只 pad 不截断（docstring 称对齐原版 89-93 行）；本移植一致。
- 调用方 pipeline 用 pi[:core_n] 裁剪到目标段，多余帧被丢弃（实测 pipeline 正常）。
- 唯一问题是 docstring 写"返回 [p_len]"，实为可能 p_len+1 —— 文档瑕疵，非功能错误。
