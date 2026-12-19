# BUG-007: set_clarity_mix 模块级全局在并发 API 请求间竞态（跨请求串味）

- **严重度**: 中等（静默错误：并发请求拿到别的请求的 clarity_mix，输出不可预期）
- **模块**: runtime/models/vits.py : _ENC_CLARITY_MIX / set_clarity_mix (L99-111, L744)
  + runtime/api.py : /infer (L445-446)、/batch (L606-607)
- **发现时间**: 2026-10-11

## 现象
`/infer` 与 `/batch` 每次请求先调用 `set_clarity_mix(clarity_mix)` 修改**模块级
全局** `_ENC_CLARITY_MIX`，随后推理在 vits.py:744 读取该全局。FastAPI 用
线程池并发处理同步路由（`def infer` 非 async），两个并发请求会互相覆盖该全局：
请求 A 设 0.2，请求 B 设 1.0，A 的推理可能读到 1.0（或反之）→ 输出与请求参数不符。

## 复现
脚本: `sandbox/bug_clarity.py`
命令: `.venv\Scripts\python.exe "E:\valkyr-api-python\projects\RVC-Audit2\sandbox\bug_clarity.py"`

实际输出（两线程各 50 次设值+读值，模拟请求的 set→推理读取窗口）:
```
total=100 mismatch=6
  串味: ('A', 0.2, 1.0)
  串味: ('A', 0.2, 1.0)
  ...（6 次：请求 A 设 0.2，实际读到 1.0）
BUG-007 reproduced
```

## 根因
```python
# vits.py
_ENC_CLARITY_MIX = float(...)          # 模块级全局
def set_clarity_mix(mix):
    global _ENC_CLARITY_MIX
    _ENC_CLARITY_MIX = ...             # 无锁写
# 推理读：mix = _ENC_CLARITY_MIX       # L744
```
`/infer` L445 `set_clarity_mix(clarity_mix)` 与推理之间无任何互斥；多线程下
"设置→读"非原子，且 clarity_mix 是**每请求参数**而非进程常量。

## 预期依据
每请求参数不应通过进程级可变全局传递（Python 语义：模块全局在所有线程间共享）。
对比同文件其他每请求参数（pitch/index_rate/…）均通过函数参数传递，唯独
clarity_mix 走全局，属设计不一致。

## 影响
- 并发推理（WebUI 多标签/多用户）时 clarity_mix 串味，输出音色与请求不符。
- 属静默错误（无异常），难以复现排查。
- `/batch` 在整个批量循环期间持有该全局，与其它请求冲突面更大。

## 备注
- 单请求顺序执行时行为正确（vc_single 内无并发）。
- 修复方向：把 clarity_mix 作为参数传入 vits 推理链（或线程局部/contextvar），
  而非模块全局。此处仅记录，不改原项目。
