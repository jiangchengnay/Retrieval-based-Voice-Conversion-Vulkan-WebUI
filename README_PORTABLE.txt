RVC-Vulkan v0.7.0-prealpha Portable (Windows x64)

前提：已安装 Vulkan 运行时/显卡驱动（Vulkan-capable GPU）。本包不含模型权重（.pth）。
本包已包含 Python 运行环境、rvc_core.dll（Windows x64）、HuBERT/RMVPE（及可选 FCPE）基础权重。

L1 smoke（不需要模型）：
1) cd 到解压目录
2) python\python.exe smoke_test.py

L2 完整推理 smoke（需要模型）：
  python\python.exe smoke_test.py --model assets\weights\your_model.pth

推理示例：
  python\python.exe run.py --audio examples\minimal\input_5s.wav --model assets\weights\your_model.pth --mode l2 --out outputs\out.wav

WebUI（未端到端测试，仅实验入口）：
  python\python.exe -m runtime.api --port 7865 --open

已知限制：
- 仅在 AMD Radeon Pro VII (Vulkan proprietary 25.8.1) / Windows 上做过 smoke 验证；其他 Vulkan 设备未验证。
- 训练速度约 4.9x 官方 CUDA 基线（非产品化）；WebUI/实时变声未端到端测试。
- grid limits 已改为按设备 VkPhysicalDeviceLimits 查询（本次修复）；tile 启发式/shader local_size/buffer staging/DLL 路径等硬编码仍未参数化。
- 不含 torch/CUDA；不含模型权重/索引/个人数据。

中文路径下控制台可能显示乱码（如 C:\\����\\），不影响功能。如需正常显示，先执行 chcp 65001，或设置环境变量 PYTHONIOENCODING=utf-8 再运行。
