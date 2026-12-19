# BUG-013: change_rms 对空输出音频触发 ZeroDivisionError（而非优雅处理）

- **严重度**: 轻微（边界；ZeroDivisionError 而非清晰错误/空输出）
- **模块**: runtime/pipeline.py : change_rms (L148-168) → _interp_linear_size (L189-209)
- **发现时间**: 2026-10-11

## 现象
change_rms(data1, data2, ...) 当 data2 为空数组（n_out=0）时：
    r1 = _interp_linear_size(r1, 0)
    r2 = _interp_linear_size(r2, 0)
_interp_linear_size 内 `(L_in / n_out)` 除零 → **ZeroDivisionError: division by zero**。

## 复现
脚本: sandbox/probe_interp0.py
    change_rms(np.zeros(100,f32), np.zeros(0,f32), 16000, 16000, 0.5)
    → ZeroDivisionError: division by zero

## 根因
_interp_linear_size (L197-201)：
    src = (np.arange(n_out) + 0.5) * (L_in / n_out) - 0.5
n_out=0 时 `L_in / n_out` 为除零。change_rms 未在入口校验 data2 非空，
也未对 n_out=0 短路返回空数组。

## 预期依据
空输入应返回空输出或抛清晰 ValueError，而非底层 ZeroDivisionError。
change_rms 的其它分支（rate=0/1、不同 sr）均正常（sandbox/probe_ret_null.py）。

## 可达性
pipeline.pipeline 后处理调 change_rms(audio, audio_opt, ...)；audio_opt 由
`np.concatenate([r for r in results if r is not None])` 产生——若全部块被跳过，
np.concatenate([]) 会先抛 ValueError（"need at least one array"），故默认路径
不会到达本 bug。仅在直接调用 change_rms 传空数组、或未来重构后可达。
属潜在边界缺陷（低可达性）。

## 修复方向
change_rms 入口 `if n_out == 0: return empty`，或 _interp_linear_size 对 n_out<=0
返回空/抛 ValueError。仅记录，不改原项目。
