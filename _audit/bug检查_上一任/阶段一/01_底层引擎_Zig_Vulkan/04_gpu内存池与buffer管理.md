#04 GPU内存池与Buffer管理 PersistentBuffer J25子分配器
【模块来源】engine Zig PersistentBuffer、J25 suballocator，docs/02‑技术架构.md

⚠️【P1风险】J25子分配器分配失败返回处理依赖上层Python判断
1. 显存耗尽时子分配返回空句柄；
2. 静态看Zig侧不会直接crash，但如果Python FFI调用处忽略返回码，会使用非法buffer句柄，GPU计算全部损坏。

⚠️【P2风险】PersistentBuffer常驻权重池，DLL层无卸载接口
权重一旦进入PersistentBuffer，DLL没有提供接口释放单组权重；
只能整个池销毁。上层Python无法卸载单个模型权重；多次加载模型显存只会上涨。

⚠️【P1风险】Buffer生命周期完全交给Python GC控制
DLL侧buffer释放逻辑依靠Python对象__del__析构触发FFI释放函数；
Zig没有额外引用计数保护。Python GC时机不可预测，显存不会立刻归还。
进程异常终止时，DLL析构逻辑完全不会执行，GPU资源残留。

🚧【缺口】
1. 没有FFI接口查询当前显存占用（已分配/剩余）；上层Python无法监控显存状态。
2. 没有显存压缩/权重卸载到系统内存的swap机制。

❓待运行验证
1. 反复加载多个不同模型，观测Vulkan显存持续上涨；
2. 强制GC，确认buffer释放时机；
3. 制造显存耗尽场景，观察上层是否识别分配失败。
