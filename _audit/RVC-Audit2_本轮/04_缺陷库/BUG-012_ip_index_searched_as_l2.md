<path>E:\valkyr-api-python\projects\RVC-Audit2\04_缺陷库\BUG-012_ip_index_searched_as_l2.md</path>
<type>file</type>
<content>
1: # BUG-012: IP（内积）索引被当 L2 检索 —— faiss IndexFlatIP 语义丢失
2: 
3: - **严重度**: 中等（静默错误：IP 度量的索引返回 L2 最近邻，检索结果错误）
4: - **模块**: runtime/faiss_reader.py : read_faiss_index (L523) + runtime/retrieval.py :
5:   FeatureIndex.search (L142-143)
6: - **发现时间**: 2026-10-11
7: 
8: ## 现象
9: faiss 的 IndexFlatIP（metric_type=0，内积）被 read_faiss_index 解析为
10: FeatureIndex(metric="IP")，但 FeatureIndex.search 恒走 `search_l2`（L2 距离），
11: **忽略 metric**。故 IP 索引被当成 L2 检索，返回的是 L2 最近邻而非最大内积。
12: 
13: ## 复现
14: 脚本: sandbox/probe_ip3.py（构造最小 IndexFlatIP 二进制 → 解析 → 检索）
15: 输出:
16:     metric: IP
17:     row0: L2=[13,10,7]  IP=[13,10,7]  same=True
18:     row1: L2=[5,12,1]   IP=[3,5,8]    same=False
19:     row2: L2=[5,12,14]  IP=[3,5,8]    same=False
20:     row3: L2=[6,2,9]    IP=[11,6,3]   same=False
21:     row4: L2=[1,14,12]  IP=[14,12,1]  same=False
22: （5 行中 4 行 L2 结果 ≠ IP 正确结果。）
23: 
24: ## 根因
25: retrieval.py:
26:     def search(self, query, k=8):
27:         return search_l2(np.asarray(query,...), self._vectors, k=k)  # 恒 L2
28: FeatureIndex.metric 仅被保存/读取（save/load），**从未参与检索**。
29: retrieval.py L111 注释自承"L2 或 IP（内积未实现加权差异，先支持 L2）"，
30: faiss_reader L523 却把 IP 索引的 metric 原样传入 FeatureIndex。
31: 
32: ## 预期依据
33: 索引声明 metric=IP 即要求按内积检索（faiss 语义）。当前实现检索语义与声明不符。
34: （注：RVC 训练默认产 L2 索引，故现网默认路径不触发；但 faiss_reader 显式
35: 支持解析 IndexFlatIP，解析出来却错误检索——解析能力与检索能力不匹配。）
36: 
37: ## 影响
38: - 用户提供 IP 度量的 faiss 索引（.index）时，检索结果错误 → 变声音色/清晰度偏差。
39: - 静默（无异常/警告）。
40: - faiss_writer 的"度量铁律"（仅写 L2、拒绝 IP）说明作者已知 IP 未实现；
41:   但**读**路径未做同样拒绝，形成不对称。
42: 
43: 

## 补充：IVFIndex 同样忽略 metric
sandbox/probe_ip_ivf.py：IVFIndex(metric="IP") 的 search 也恒走 L2（5/5 行结果 ≠ IP 正确），
即 metric 在 IVFIndex 中同样不参与检索。BUG-012 覆盖 FeatureIndex 与 IVFIndex 两者。

## 修复方向
44: FeatureIndex.search 按 metric 分派（IP 用 -q@db.T 排序），或 load/read 时对
45: IP 显式 NotImplementedError（与 faiss_writer 对称）。仅记录，不改原项目。
46: 

(End of file - total 46 lines)
</content>