# BUG-010: AutogradTape 算子在输入 dtype ≠ tape dtype 时 grad_of 返回 None（梯度丢失）

- **严重度**: 中等（梯度静默丢失；训练若参数 dtype 与 tape dtype 不一致则对应参数不更新）
- **模块**: runtime/models/vits_train.py : deweight_norm (L1196-1229) / _td (L94) / grad_of (L1531)
- **发现时间**: 2026-10-11

## 现象
tests_weightnorm_train 崩溃：
    TypeError: unsupported operand type(s) for -: 'NoneType' and 'float'
    at tests_weightnorm_train.py:152  t.grad_of(v3) - num[0]
即 `t.grad_of(v3)` 返回 None（梯度从未存到 v3 的 id 上）。

## 根因（已定位）
deweight_norm 内：
    v64 = _td(w_v)          # _td = np.asarray(a, dtype=_td_dtype())
    ...
    def bp(go, _v=v64, ...):
        return [(_v, gv), (_g, gg)]   # 梯度 keyed 到 _v（转换后的副本）
backward 把梯度存到 `id(_v)`。而 `_td_dtype()` 默认 **float32**（RVC_TRAIN_TAPE_F32=1）。
- 输入 f32：`np.asarray(f32, f32)` 返回**同一对象** → id 相同 → grad_of 正常。
- 输入 **f64**（测试用的 dtype）：`np.asarray(f64, f32)` 产生**新副本** → 梯度存到
  副本 id，`grad_of(原 f64 数组)` 查 id(原) → None。

复现（sandbox/bug_dw_grad2.py）：
    _td_dtype = float32（默认）
    f64 input grad_of: False     ← 梯度丢失
    f32 input grad_of: True
    RVC_TRAIN_TAPE_F32=0 时 f64 input grad_of: True

## 预期依据
tape 的 grad_of(arr) 契约是对**调用方传入的数组**返回其梯度。算子在内部转换 dtype
后，反向 ref 应指回**原始输入**（或其 id），而非转换副本。当前实现把 ref 绑到副本，
破坏了该契约——凡输入 dtype 与 tape dtype 不符，梯度即静默丢失。

## 影响
- tests_weightnorm_train 崩溃（回归门禁失效，同 BUG-002/005 类）。
- 潜在训练 bug：若训练参数 dtype 与 tape dtype 不同（如 RVC_TRAIN_TAPE_F32=0 而参数
  为 f32，或参数为 f16 而 tape f32），对应参数的梯度恒为 None → **该参数不被优化器
  更新**（静默不训练）。当前默认路径参数与 tape 同为 f32，故实际训练未暴露。
- 与 docstring "_td 按 tape dtype 转换" 语义自洽，但算子未把"原数组"传回 bp。

## 修复方向
算子在 bp 的 ref 列表里返回**原始输入对象**（w_v/w_g），梯度按 tape dtype 计算后
适配；或在 grad_of 里按 dtype+shape 回退匹配。仅记录，不改原项目。
