# BUG-004: dec 常驻(resident) 与非常驻数值路径偏差 ~1e-3（超测试阈值 1e-4）

- **严重度**: 中等（常驻/回退两路径输出不一致，静默数值偏差）
- **模块**: runtime/models/vits.py dec resident 路径 (_dec_resident_forward L1652+) vs 逐次/回退路径
- **发现时间**: 2026-10-11

## 现象
tests_persistent 首个 vulkan 用例 AssertionError：常驻 vs 非常驻 max|Δ| > 1e-4（实测 4.88e-4 ~ 1.0e-3）。

## 隔离（sandbox/bug004_isolate.py，全新实例、固定输入 seed=42）
    A(全新, resident) vs B(全新, 先 free_all 再 infer): 1.023e-3
    C 同实例: run1 vs run2(中间 free_all): 1.023e-3
    C run1 == A (0.0);  C run2 == B (0.0)
    D 同实例: free_all 两次后 run2 仍 == B
=> 差异**纯粹来自 dec 常驻权重路径 vs 非常驻路径**，与 free_all 无关（free_all 只是
   把实例切到非常驻路径）。

## 根因
dec 的两条执行路径数值不同：
- resident（_dec_resident_forward）：整段单 BatchRunner、cond 融合进 bias
  (b + cond[:,:,0])、级间 BatchTensor 全 GPU 流转、就地累加平均；
- 非常驻/逐次：逐级 conv 经 numpy 往返、bias 单独广播加。
两条路径 docstring 声称"数值与逐级 batch 位级一致、与逐次差 ≤1e-4"，但实测
差达 1.0e-3，是声明阈值的 10 倍。差异来源可能是 cond 融合 bias 的舍入顺序、
或 GPU 就地累加 vs numpy 广播加的浮点结合律差异被 dec 多层放大。

## 预期依据
tests_persistent 自身断言"常驻 vs 非常驻 max|Δ| < 1e-4"（L143），docstring
（vits.py L1672-1673）亦声明"≤1e-4"。当前不满足 → 契约被违反。

## 影响
- 训练/推理若混用常驻与非驻路径，同一输入输出不同（~1e-3，听感通常不可察，
  但破坏"逐位一致"保证）。
- vc.get_vc 多模型切换 free_all 后同实例继续推理，会从常驻切到非驻 → 切换前后
  同模型输出突变 ~1e-3。
- 与 tests_vits 中 dec batch 一致性（max|Δ|<1e-4 通过）对比：resident 路径才是
  那个超阈值的；batch 路径 vs 逐次 = 0。

## 复现
脚本: sandbox/bug004_isolate.py
命令: .venv\Scripts\python.exe "E:\valkyr-api-python\projects\RVC-Audit2\sandbox\bug004_isolate.py"
或:   .venv\Scripts\python.exe -m runtime.tests_persistent（AssertionError 退出）
