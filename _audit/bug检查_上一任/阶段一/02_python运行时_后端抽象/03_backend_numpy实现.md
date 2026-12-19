# 03 backend_numpy实现 runtime/backend_numpy.py
【模块来源】runtime/backend_numpy.py

⚠️【P2风险】numpy算子全部f64默认精度，内存占用大
numpy默认float64计算；推理场景不需要f64，显存/内存压力翻倍。
训练链路f64是有意设计；推理链路没必要f64。

⚠️【P1风险】部分算子边界输入鲁棒性不足
极端值、零张量、空shape输入，部分numpy实现可能出现nan/inf，没有拦截。

⚠️【P2风险】没有BLAS加速配置
numpy matmul依赖默认BLAS；没有检查openblas/mkl配置，大矩阵性能差异大。

🚧【缺口】
1. 算子实现和Vulkan后端算子不是一一对应；部分算子签名有差异，双轨切换时存在行为不一致。
2. 没有精度对齐测试，确保numpy和vulkan输出误差在允许范围。

❓待运行验证
1. 零张量、极小值输入各算子，观察是否nan。
