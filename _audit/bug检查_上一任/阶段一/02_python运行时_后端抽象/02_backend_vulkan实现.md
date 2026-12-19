# 02 backend_vulkan实现 runtime/backend_vulkan.py
【模块来源】runtime/backend_vulkan.py、runtime/vulkan_ops.py

🐞【P0 根源Bug】VulkanBackend全局单例 + BatchRunner单例，多线程并发无锁
1. VulkanBackend实例全局唯一；
2. 内部调用vulkan_ops.BatchRunner全局单例；
3. __call__方法提交算子任务，内部状态可变；
4. 完全没有threading.Lock互斥保护。
5. FastAPI多线程并发推理时，多个线程同时提交算子，任务队列错乱 → 输出音频损坏、进程崩溃。

🐞【P1 Bug】算子shape超过dispatch上限8192无前置校验
1. 所有算子conv1d/matmul/softmax等入口，均未校验最后一维≤8192。
2. 超限直接透传给DLL，触发越界计算，输出损坏。
3. 没有抛出ValueError，静默失败。

⚠️【P1风险】部分DLL调用忽略返回值
部分底层调用没有检查返回码；DLL内部失败Python上层无感知，继续计算输出错误结果。

⚠️【P1风险】显存资源无显式释放接口
1. VulkanBackend没有close()/release()方法。
2. 权重buffer、中间buffer全部依赖Python GC回收。
3. 长时间运行Web服务，显存逐步上涨不释放。

⚠️【P2风险】算子输入数据类型校验缺失
传入非float32张量，直接转ctypes可能内存越界或静默计算错误。

🚧【缺口】
1. 没有算子fallback机制；某个算子Vulkan不支持时，不会自动回退numpy。
2. 没有性能统计，每个算子耗时不可见。

❓待运行验证
1. 并发2线程同时调用backend算子，复现输出错乱。
2. 传入shape>8192张量，观察输出。
