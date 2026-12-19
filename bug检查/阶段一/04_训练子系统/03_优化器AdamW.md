# 03 优化器AdamW
【模块来源】runtime/nn_backward.py、engine op30-37、docs/02-技术架构.md

📝【文档不一致】引擎已实现GPU AdamW算子，但业务未启用
1. Zig引擎op30~37完整实现AdamW就地元素算子；
2. Python训练代码仍然使用纯Python/numpy实现AdamW；
3. 原因：GPU版本实测比Python慢3倍，所以弃用。
4. 问题：代码中没有任何日志提示用户"Vulkan已启用，但优化器仍运行在CPU"。

⚠️【P2风险】大模型AdamW Python执行成为训练瓶颈
模型参数量大时，参数更新全部在CPU Python循环；
训练速度瓶颈从GPU转移到CPU优化器。

⚠️【P2风险】AdamW参数dtype不统一
权重f32/f64混合，优化器状态（动量等）dtype可能与权重不一致；
数值精度损失。

🚧【缺口】
1. 没有LAMB等大batch优化器可选。
2. 没有优化器状态保存/加载完整校验。

❓待运行验证
1. 大模型训练，观测CPU占用率是否成为瓶颈。
