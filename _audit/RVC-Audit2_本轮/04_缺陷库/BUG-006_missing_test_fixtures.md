# BUG-006: 多个测试套件依赖未随仓库提供的固定音频资产（无 fixture 生成）

- **严重度**: 轻微（测试基建缺口；影响回归覆盖与 CI 可信度）
- **模块**: runtime/tests_vc.py、tests_pipeline.py、tests_e2e.py（_tmp_test_speech16k.wav）
  runtime/tests_vits_train.py、tests_vits_train_r4.py、models/tests_weightnorm_train.py（_tmp_test_sine16k.wav）
- **发现时间**: 2026-10-11

## 现象
以下套件在缺资产时崩溃/SKIP，且仓库无生成逻辑（无 conftest.py / fixture）：
```
tests_vc:       RuntimeError: 音频文件无法解码 ... _tmp_test_speech16k.wav: System error.
tests_pipeline: AssertionError: 缺少资产/输入: ...\_tmp_test_speech16k.wav
tests_e2e:      RuntimeError: 音频文件无法解码 ... _tmp_test_speech16k.wav
tests_vits_train: SKIP: 缺少 _tmp_test_sine16k.wav（训练冒烟不执行）
```
（本审计临时用 gen_asset.py / gen_sine.py 在项目根生成后，tests_vc 全过 0 fail。）

## 根因
tests_vc.py L68 setup_assets() 只拷贝模型/构造格式B，**不生成音频**；
AUDIO_PATH（L49）指向项目根 `_tmp_test_speech16k.wav`，仓库未提供，
也无 setup fixture 生成。grep 全仓库无 `_tmp_test_speech16k` 的写入口。

## 预期依据
测试应自带资产生成（自包含），否则在干净 checkout 上必然失败/跳过。
对比：tests_vits_train.py 会用 test 生成的 exp 数据（_build_smoke_data），
但音频仍依赖外部 `_tmp_test_sine16k.wav`（L198）。

## 影响
- 干净环境/CI 上 tests_vc / tests_pipeline / tests_e2e 无法运行（覆盖为零）。
- tests_vits_train 训练冒烟长期 SKIP（叠加 BUG-005）。
- 与 BUG-002/BUG-005 同属"回归门禁失真"。
