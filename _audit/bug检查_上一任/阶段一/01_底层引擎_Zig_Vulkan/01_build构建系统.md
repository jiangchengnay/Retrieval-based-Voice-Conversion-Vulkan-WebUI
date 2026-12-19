# 01_build构建系统
【模块来源】engine/build.zig，engine/build.zig.zon

🐞【P3 文档‑代码不一致】
文档docs/02‑技术架构.md写死权威DLL路径 `D:\tmp_zig_build\bin\rvc_core.dll`；
build.zig实际默认输出路径为 `zig‑out/bin/rvc_core.dll`。
D:\tmp_zig_build 是开发者个人本地调试临时目录，不属于构建脚本输出，其他开发者编译会找不到DLL，文档会造成误导。

⚠️【P2 风险】构建脚本未嵌入版本号到rvc_core.dll
1. 编译产物DLL内部没有写入版本字符串、git commit哈希。
2. Python运行时没有API读取DLL编译版本；Python代码与DLL版本不匹配时，会出现随机崩溃、神秘计算错误，**无任何提示告警**。

🚧【缺口】
1. build.zig没有配置CI交叉编译脚本；没有Windows Release优化配置说明。
2. 没有编译时选项开关，可以关闭Vulkan调试日志。

❓待运行验证
1. 手动将旧版本rvc_core.dll替换新版本Python代码，观察是否发生随机异常。
