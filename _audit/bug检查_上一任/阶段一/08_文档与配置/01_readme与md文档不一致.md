# 01 readme与md文档不一致
【模块来源】README.md、docs/*.md

🐞【P3 文档Bug】README架构文档链接断裂
README.md写着：架构/移植对照 → docs/ARCHITECTURE.md
实际文件名：docs/02-技术架构.md
点击链接404。

🐞【P3 文档Bug】技术架构文档写死开发者本地DLL路径
docs/02-技术架构.md：权威构建路径 D:\tmp_zig_build\bin\rvc_core.dll
这是作者个人本地临时目录，不是构建脚本输出路径；
其他开发者按文档编译找不到DLL。

📝【不一致】README快速上手端口与默认值
README示例：python -m runtime.api --port 8000
需要确认uvicorn默认端口是否也是8000，若默认不同会造成用户困惑。

📝【不一致】功能状态标记粒度粗
README只标记整体✅/🚧；
算子级、子模块级完成状态没有详细列表；
用户无法知道哪些算子已实现哪些未实现。

📝【不一致】环境变量说明不全
RVC_BACKEND_STRICT等环境变量README没有说明；
只有深度文档才提到。

📝【不一致】硬件支持说明
README写A卡/I卡CPU方案；
实际Vulkan支持AMD显卡GPU加速，文档没有明确说明Vulkan对AMD的支持情况。

🚧【文档缺口】
1. 没有部署打包文档。
2. 没有常见故障排查文档。
3. 没有算子支持列表详细文档。
4. 没有性能基准测试报告。
