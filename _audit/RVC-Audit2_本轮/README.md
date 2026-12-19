# RVC-Audit2 —— RVC-Vulkan 全链路缺陷审计

本目录是 RVC-Vulkan（`E:\valkyr-api-python\projects\rvc-vulkan`）的独立缺陷审计产出。
**只读原项目**，所有结果写在本目录。

## 快速导航
- `00_总览/` —— 总索引、进度、方法说明、测试副产物说明
- `01_架构分析/` —— 第一层（架构级）+ 第四层（引擎 FFI）结论
- `02_模块清单/` —— 逐模块登记与状态
- `03_疑点/` —— 待验证/已降级疑点
- `04_缺陷库/` —— **已验证的真 bug（13 条，一条一文件）**
- `05_无法复现/` —— 排除项（本轮为空）
- `06_已排除/` —— 验证后非 bug（本轮为空）
- `sandbox/` —— 每个 bug 的复现脚本 + 大量数值对照脚本

## 13 条已确认缺陷
| 编号 | 标题 | 严重度 |
|---|---|---|
| BUG-001 | _conv_t1d_split_gpu output_padding!=0 输出错位 | 中等 |
| BUG-002 | BatchTensor.numpy() 文档/行为/测试不一致 | 轻微 |
| BUG-003 | _IVF_D2_CACHE 仅按 shape 键，同形不同内容检索错 | 中等 |
| BUG-004 | dec resident vs 非常驻数值偏差 ~1e-3 | 中等 |
| BUG-005 | tests_vits_train 训练冒烟必然 ValueError | 中等 |
| BUG-006 | 多测试依赖未随仓库提供的固定音频资产 | 轻微 |
| BUG-007 | set_clarity_mix 模块全局并发竞态 | 中等 |
| BUG-008 | 输出池复用默认值与 docstring 矛盾 | 轻微 |
| BUG-009 | FCPE _decode 除零 NaN（直接调用可达） | 轻微 |
| BUG-010 | AutogradTape 输入 dtype≠tape dtype 时梯度丢失 | 中等 |
| BUG-011 | SmartSampler 段最优保存当前权重而非最优快照 | 中等 |
| BUG-012 | IP 索引被当 L2 检索（FeatureIndex/IVFIndex） | 中等 |
| BUG-013 | change_rms 空输出触发 ZeroDivisionError | 轻微 |

## 每条缺陷包含
现象 / 复现（脚本+命令+实际输出）/ 根因 / 预期依据 / 严重度。

## 复现总入口
所有最小复现脚本在 `sandbox/bug_*.py`；验证/对照在 `sandbox/op_*.py`、`probe_*.py`。
命令模板：
    cd E:\valkyr-api-python\projects\rvc-vulkan
    .venv\Scripts\python.exe "E:\valkyr-api-python\projects\RVC-Audit2\sandbox\<脚本>.py"

## 验证基线（未发现缺陷）
- 算子 numpy-vs-Vulkan：rel<1e-6（matmul/layernorm/softmax/rmsnorm/conv1d/convT1d/conv2d/add/mul/embedding）
- 官方测试套件：多数 PASS（详见 00_总览/进度.md）
- 大量边界/对照脚本见 sandbox/

## 重要：人工复核
请抽查 `04_缺陷库/` 的复现脚本亲自运行；跑不出来的应删除（防误报）。
