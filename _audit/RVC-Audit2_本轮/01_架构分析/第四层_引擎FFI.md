# 第四层：引擎与 FFI（Vulkan / Zig / GLSL）

## 结构
- engine/src/{ffi,engine,buffer,recorder,pipeline,graph,vk,main}.zig + shaders/*.comp
- FFI 契约（ffi.zig）：所有导出返回 i32（0=ok，-1=err），句柄为 i64；错误经全局
  g_err_mutex 保护的错误缓冲（线程安全）。每个 engine 调用经 Engine.mutex 串行。
- recorder.zig：命令缓冲批处理器，MAX_INFLIGHT=4 帧，依赖跟踪 barrier（P1-9），
  async 提交 + waitAll。
- buffer.zig：static/device_only/suballocator 三种 buffer；staging 常驻 ctx。

## 观察（未发现可复现缺陷）
1. FFI 边界：rvc_mem_upload 对 n<0 返回 -1；handle<=0 → handleErr()。
   返回码大多被 Python 侧 _vulkan._check 检查（P1-002 已修复历史漏检）。
2. 依赖跟踪 barrier（recorder.dispatchView L353-411）：RAW/WAW/WAR 判定逻辑自洽；
   capacity 溢出时强制 barrier（保守正确）。**数值验证**：BatchRunner 全部测试
   rel<1e-7、hubert batch maxdiff=0 → 实测正确。
3. buffer.descriptorInfoView 对 offset/len 做 clamp（越界安全）。
4. output pool 复用 fill_zero（F3-B）：常用算子 pool on/off maxdiff=0（本审计验证）。
5. staging download 用 HOST_CACHED + vkInvalidateMappedMemoryRanges（non-coherent
   标准流程，正确）。

## 疑点（无法在 Python 层独立复现，需引擎单测）
- E-001 跨 submission 内存可见性：async 批处理下多个命令缓冲提交到同一 queue，
  recorder 在 endAndSubmitAsync 清空依赖跟踪（注释称"新命令缓冲是新依赖域"）。
  Vulkan 规范下**跨 submission 的内存写可见性需要 barrier/semaphore**，仅同 queue
  顺序执行不保证内存可见。但实测 batch 数值逐位正确（可能依赖驱动队列顺序行为）。
  需引擎侧/validation layer 验证；无 validation layer（运行日志提示未安装）。
- E-002 输出池跨帧复用 + async：池 buffer 可能被不同 in-flight 帧同时引用；
  实测无问题，但理论上需要同步保证。

## 结论
引擎层未发现可复现缺陷；数值经 Python 侧大量对照验证通过。E-001/E-002 为理论疑点，
需引擎单测 / validation layer 才能定论（本环境无 validation layer）。
