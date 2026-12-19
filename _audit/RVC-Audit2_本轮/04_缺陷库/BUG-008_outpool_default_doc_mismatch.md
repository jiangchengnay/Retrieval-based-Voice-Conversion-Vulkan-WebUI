# BUG-008: 输出池复用默认值与文档/注释矛盾（文档缺陷）

- **严重度**: 轻微（文档-代码不一致；数值污染未复现）
- **模块**: runtime/vulkan_ops.py : _OUT_NO_POOL (L208) + _alloc_output docstring (L895-899)
- **发现时间**: 2026-10-11

## 现象
_alloc_output docstring（L895-899）声明：
> 默认 RVC_OUT_NO_POOL=1 不复用……精修 shader 覆写后可设 RVC_OUT_NO_POOL=0 恢复复用。

但代码 L208：
    _OUT_NO_POOL = os.environ.get("RVC_OUT_NO_POOL", "0") != "0"
未设环境变量时 _OUT_NO_POOL=False → **池复用默认开启**（与 docstring 相反）。
实测（sandbox/bug_outpool.py）：RVC_OUT_NO_POOL env=None → _OUT_NO_POOL=False → 复用开启。

## 数值影响验证（未复现污染）
sandbox/bug_pool_corrupt.py：对 conv1d/conv_t1d/conv2d/matmul/layernorm，
池 on vs 池 off（固定输入）逐位对比 **maxdiff=0** —— 常用算子 shader 覆写完整，未复现历史高频污染。
故本缺陷降级为**纯文档不一致**（不否定其价值：docstring 契约与实现不符会误导维护）。

## 预期依据
docstring 是对调用方的契约声明；声明"默认不复用"与实际"默认复用"矛盾。

## 备注
- 历史回归根因（未全量覆写 shader）在当前常用算子未复现，但全部 shader 未逐一验证。
- 修复：docstring 与 L208 默认值二选一对齐。
