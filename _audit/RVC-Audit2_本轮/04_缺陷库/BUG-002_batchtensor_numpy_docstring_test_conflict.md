# BUG-002: BatchTensor.numpy() 文档/行为/测试三者不一致（测试套件红灯）

- **严重度**: 轻微（文档/测试缺口；不改运行行为，但 tests_backend 套件 FAIL）
- **模块**: runtime/vulkan_ops.py : BatchTensor.numpy (L2193-2207) + runtime/tests_backend.py : L834-841
- **发现时间**: 2026-10-11

## 现象
`runtime.tests_backend` 有 1 项 FAIL：
```
[FAIL] BatchTensor.numpy() commit 前抛 RuntimeError
总计: 85 PASS / 1 FAIL / 0 SKIP  [exit code: 1]
```

## 根因（三者矛盾）
1. **docstring**（vulkan_ops.py L2196-2200）自称："未 commit 时自动先 commit()……commit
   之前调用抛 RuntimeError" —— 同段自相矛盾（既说自动 commit 又说抛错）。
2. **实现**（L2204-2205）：`if not self._runner._committed: self._runner.commit()`
   —— **自动 commit**，不抛错。
3. **测试**（tests_backend.py L837-841）：`c.numpy()` 后 `except RuntimeError: pre_ok=True`
   —— 期望**抛错**（旧行为）。

即：实现早已改为"自动提交"（T-H7 链式需求），但 docstring 与测试未同步更新。

## 复现
命令: `.venv\Scripts\python.exe -m runtime.tests_backend`
（输出含上述 FAIL，退出码 1）

## 预期依据
测试断言与 docstring 均声明"commit 前抛 RuntimeError"；实现与之相反。
无论以哪方为准，都存在不一致：应统一为"自动 commit"（则改测试+docstring），
或恢复抛错（则改实现）。当前状态是 CI 红灯（回归门禁失效）。

## 影响
- tests_backend 无法作为"全绿"回归基线，掩盖后续真实回归。
- 不影响正常推理路径（自动 commit 是设计意图）。
