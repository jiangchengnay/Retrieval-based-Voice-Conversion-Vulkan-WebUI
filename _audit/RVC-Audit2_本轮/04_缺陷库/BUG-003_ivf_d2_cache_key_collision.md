# BUG-003: _IVF_D2_CACHE 仅以 shape 为键，同形状不同内容的 IVF 索引检索结果错误

- **严重度**: 中等（静默数值错误——检索距离错、近邻错，最终变声音色错误）
- **模块**: runtime/pipeline.py : _IVF_D2_CACHE / _ivf_strict_search (L61, L110-115)
- **发现时间**: 2026-10-11

## 现象
`_IVF_D2_CACHE` 用 `vecs.shape` 作为键缓存桶向量的 L2 范数平方 `d2 = ||d||^2`。
若进程内先后使用**两个形状相同、内容不同**的 IVF 索引（如 A 后 B），
B 的检索会命中 A 缓存的 d2（`d2[cand]` 取的是 A 的范数）→ 距离公式
`q2 + d2[cand] - 2 q·d` 中 `d2` 与 `vecs` 不匹配 → 距离错、top-k 近邻错。

## 复现
脚本: `sandbox/bug_ivf_cache.py`
命令: `.venv\Scripts\python.exe "E:\valkyr-api-python\projects\RVC-Audit2\sandbox\bug_ivf_cache.py"`

实际输出:
```
B stale-cache vs fresh maxdiff scores = 39496.796875
B idx equal: False
cache keys: [(200, 16)]
```
（索引 B 在 A 之后检索，结果与"清缓存后单独算 B"差异巨大，近邻索引不同。）

## 根因
```python
_IVF_D2_CACHE: dict = {}  # 键 = vecs.shape
...
d2 = _IVF_D2_CACHE.get(vecs.shape)
if d2 is None:
    d2 = np.einsum("nd,nd->n", vecs, vecs)
    _IVF_D2_CACHE[vecs.shape] = d2
```
缓存键 `vecs.shape` 无法区分"同形状的不同向量集"。RVC 特征索引通常维度固定
（如 v2 = 768d），不同实验/说话人索引极易出现相同 (N, D) shape → 冲突。

## 预期依据
d2 是**特定向量集**的函数；对不同内容向量集必须重新计算。用 shape 做键
隐含假设"同形状 ⇒ 同内容"，与事实相悖（numpy 语义：数组内容不参与 shape）。

## 影响与触发
- 触发：单进程内先后对**两个同形状 IVF 索引**做推理（Web API 多模型/多索引
  切换、CLI 批量多文件多索引、pipeline 复用）。
- api.py `_model_cache` 会缓存多个 VC 实例；切换不同模型+索引即命中。
- 结果：检索混合特征错 → 变声音色/清晰度错误（静默，无报错）。
- 注：仅 nprobe==1 快速路径用该缓存；nprobe>1 走 search_l2 不受影响。
