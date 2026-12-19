# BUG-005: tests_vits_train 训练冒烟用例必然 ValueError（max_frames=80 vs lock_frames=368）

- **严重度**: 中等（测试套件无法真正验证训练冒烟；此前"21/21 PASS"是跳过假象）
- **模块**: runtime/tests_vits_train.py : test_train_smoke (L230-262)
  + runtime/train/train.py : SamplingConfig (L252-264)
- **发现时间**: 2026-10-11

## 现象
提供缺失的 `_tmp_test_sine16k.wav` 后，训练冒烟用例不再 SKIP，随即崩溃：
```
ValueError: lock_frames=368 > max_frames=80：max_frames 截断会破坏锁定不变量
  at tests_vits_train.py:238  scfg = SamplingConfig(max_frames=80)
  at train.py:262
```
未提供该 wav 时用例打印 "SKIP: 缺少 _tmp_test_sine16k.wav" 并计为 PASS —
即该用例在缺资产环境下**从未真正执行**，掩盖了这条必然失败。

## 根因
`SamplingConfig.__init__` 默认 `lock_frames=368`（T1.2 T 锁定），并在
`lock_frames > max_frames` 时主动 raise（R10 防锁定不变量被破坏）。
而测试只传 `max_frames=80`，未传 `lock_frames=0`，触发了该不变量检查。
测试构造与配置默认值不自洽（测试本意是"小 max_frames 快速冒烟"，但没关锁定）。

## 复现
1. 生成资产: `.venv\Scripts\python.exe "…\RVC-Audit2\sandbox\gen_sine.py"`
   （在项目根写 _tmp_test_sine16k.wav）
2. `.venv\Scripts\python.exe -m runtime.tests_vits_train` → traceback 如上。

## 预期依据
`SamplingConfig(max_frames=80)` 是测试自己的调用；配置校验逻辑（R10）是
有意的正确防护。二者组合必然抛错，说明测试调用参数错误（应传 lock_frames=0
或 max_frames>=368）。属测试缺陷（回归覆盖缺口），非产品代码缺陷。
**但**：它使"训练链冒烟"这一关键回归项长期失效——CI 永远看不到训练真跑。

## 影响
- 训练链（train_step/train_main/AdamW/反向）缺少真实端到端冒烟验证。
- 与 BUG-002 同属"测试门禁失真"类。
