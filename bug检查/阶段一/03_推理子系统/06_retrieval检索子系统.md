# 06 retrieval检索子系统 runtime/retrieval.py runtime/ivf_index.py
【模块来源】runtime/retrieval.py、runtime/ivf_index.py、runtime/faiss_reader.py

🐞【P1 Bug】自研ivf_index与原版faiss输出一致性未完整验证
1. 自研实现替代faiss；
2. 没有完整E2E比对测试集；
3. 检索结果偏差会直接影响音色匹配度，静默质量下降，用户无法感知。

⚠️【P1风险】索引文件损坏/版本不兼容无校验
.index文件损坏、旧版本、字节序不对；
加载时静默解析错误，检索结果完全乱序，不报错。

⚠️【P2风险】索引加载到内存，大索引内存占用高
全部索引常驻内存；没有mmap懒加载模式。
大索引库内存占用大。

⚠️【P2风险】检索topk参数无边界校验
传入过大topk，数组越界或性能骤降。

🚧【缺口】
1. 不支持增量添加索引；只能全量重建。
2. 没有索引压缩选项。

❓待运行验证
1. 损坏.index文件载入，观察是否静默错误。
2. 与原版faiss检索结果top10比对一致性。
