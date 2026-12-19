# 02 BatchRunner批量调度（Zig引擎侧）
【模块来源】engine 内部BatchRunner实现，文档docs/02‑技术架构.md

🐞【P1 Bug】dispatch硬编码上限8192，上层Python**完全没有前置校验**
1. Zig引擎侧dispatch最大上限固定8192。
2. Python runtime/vulkan_ops.py / nn / pipeline 全部没有做shape边界校验；
3. 超过8192的张量直接提交DLL，触发Vulkan dispatch越界，计算输出损坏，不会抛出错误。

⚠️【P0根源风险】BatchRunner内部状态可变，FFI接口无线程安全保障
1. BatchRunner在DLL内部维护任务队列、偏移计数器等可变状态。
2. DLL接口本身**完全没有多线程保护**。
3. 如果Python上层多线程同时调用submit_batch_op，DLL内部队列发生竞争、错乱。
> 这是WebAPI P0并发bug底层根源。

⚠️【P1风险】BatchEntry.view_offs子视图寻址缺少边界断言
子视图偏移参数完全信任上层Python传入；Zig侧缺少offset+size ≤ buffer.size断言；
非法偏移会造成GPU内存越界读写。

🚧【缺口】
1. BatchRunner没有队列满的保护；短时间大量提交算子任务，队列溢出无保护。
2. 没有查询当前队列状态的调试FFI接口。

❓待运行验证
1. 传入shape=8193张量，观察算子输出是否损坏；
2. 多线程并发调用DLL submit_batch_op，复现内部队列错乱；
3. 构造非法view_offs偏移，看是否触发越界。
