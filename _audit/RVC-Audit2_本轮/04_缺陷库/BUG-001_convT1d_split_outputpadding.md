# BUG-001: _conv_t1d_split_gpu 在 output_padding != 0 时输出错位

- **严重度**: 中等（功能异常；静默数值错误）
- **模块**: runtime/vulkan_ops.py : _conv_t1d_split_gpu (L4755-4802)
- **发现时间**: 2026-10-11

## 现象
当 conv_transpose1d 的输出元素数超过引擎 grid.x 上限、触发**时间维切分**路径
（`_conv_t1d_split_gpu`），且 `output_padding != 0` 时，每个非末尾切分块的
**最后一列输出**数值错误（掺入了错误的输入 tap）。整段 GPU 计算（未切分）无此问题。

## 复现
脚本: `sandbox/bug_convT2.py`（`sandbox/op_split.py` 亦覆盖）
命令: `.venv\Scripts\python.exe "E:\valkyr-api-python\projects\RVC-Audit2\sandbox\bug_convT2.py"`

关键: 强制 `vk._GRID_POINTS_MAX = 4000` 触发切分。

实际输出（x=[2,8,200], w=[8,16,4], s=1,p=0,op=1,d=1）:
```
oL=204 chunk=112 n_blocks=2
bad cols: [111] count 1
col 111: gpu=-6.50316 ref=-5.18594 diff=1.317e+00
```
（col 111 是 block0 的最后一列 ow1-1=111；block1 无错，因它是末尾块。）

`op_split.py` 参数扫描：`st=1,pd=0,opad=1`、`st=1,pd=1,opad=1`、
`st=2,pd=1,opad=1` 均 DIFF（maxdiff 4~8），其余 opad=0 全部 OK。

## 根因
`_conv_t1d_split_gpu` 计算块所需输入范围时，`il_hi` 公式错误地扣除了
`output_padding`：

```python
il_lo = max(0, -(-(ow0 + p - (K - 1) * d - op) // s))  # ceil 整除
il_hi = min(L - 1, (ow1 - 1 + p - op) // s)            # ← 误减 op
```

PyTorch conv_transpose1d 的坐标映射是 `ow = il*s - p + kk*d`，`output_padding`
**只影响输出长度**（在输出右侧补 `op` 列），不参与输入↔输出列坐标映射。
故正确应为（`il_hi` 不减 op）:
```python
il_lo = max(0, -(-(ow0 + p - (K - 1) * d) // s))
il_hi = min(L - 1, (ow1 - 1 + p) // s)
```
误减 op 使块输入范围少取末尾 tap（op=1,s=1 时恰少 1 个输入列），
导致该块最后一列输出缺少/错用贡献。

**旁证**: 代码注释（L4787-4789）记录了此前"误用 +2p 漏掉块尾最后一列输入
tap"的修复——同一处边界又遗留了 op 的错误扣除。用修正公式复刻切分，
与 numpy 参考 maxdiff=1.9e-6（`sandbox/bug_convT_verify.py` 验证）。

## 预期依据
PyTorch `F.conv_transpose1d` 语义：`output_padding` 在输出末维右侧补零，
不改变核滑动坐标（见 nn.py L329/L375 公式与 nn._conv_transpose1d_numpy 实现，
二者在 opad≠0 时均正确，切分版与之一致性即判据）。

## 触发条件与影响面
- 触发：`vulkan_ops.conv_transpose1d(..., output_padding>=1)` 且
  输出元素 `B*C_out*oL > _GRID_POINTS_MAX(2^31)*9/10`（超长音频/大输出）。
- 当前主推理路径（vits dec ups）用 `output_padding=0`（vits.py L360），
  故**现网默认推理不触发**；但公共算子接口接受 op≠0 且 docstring 声明支持，
  属潜在静默数值错误（未来调用/其它后端路径会踩）。
- rmvpe 用的是 conv_transpose**2d**，不受此 1d 切分影响。
