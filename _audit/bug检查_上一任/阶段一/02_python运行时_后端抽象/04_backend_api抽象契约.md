# 04 backend_api抽象契约 runtime/backend_api.py
【模块来源】runtime/backend_api.py

📝【文档状态】文档标注"草案非定稿"，代码确实处于半成品状态。

⚠️【P2风险】契约定义不完整
Backend ABC只定义了四类能力退化位；没有完整算子列表契约。
新增算子不需要修改ABC，容易出现Vulkan有numpy没有，或者反过来。

⚠️【P2风险】RVC_BACKEND_STRICT模式实现不全
部分代码路径未检查strict开关，失败仍然静默回退。
严格模式应该直接抛异常，而不是降级。

🚧【缺口】
1. 没有统一的算子能力矩阵；每个后端支持哪些算子没有明确声明。
2. 没有一致性测试套件，验证双后端输出数值一致。

❓待验证
1. 开启RVC_BACKEND_STRICT，触发不支持算子，确认是否直接抛错。
