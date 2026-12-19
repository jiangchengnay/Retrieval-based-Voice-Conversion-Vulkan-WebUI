# P1-008 safetensors 损坏文件完整性校验 修复记录

## 问题（全量bug分级总表 P1-008）
safetensors 权重文件损坏无完整性校验，静默加载垃圾张量。

## 现状核查（runtime/safetensors.py）
修复前：__init__ 只解析 header JSON（解析失败报 ValueError），但
**不做数据区边界/自洽校验**——数据区截断时 _read_tensor 只读到部分字节，
np.frombuffer 可能返回短数组或抛底层异常，存在"垃圾张量静默进入推理"
的风险路径。

## 修复方式
SafetensorsReader.__init__ 新增打开即校验（_validate_header）：
1. header 必须是 JSON 对象；
2. 数据区起点（8+head_len）不得超过文件大小（防 header 截断）；
3. 逐张量校验 data_offsets 合法（int、0≤start≤end）；
4. end ≤ 数据区可用字节数（防数据区截断）；
5. 字节数与 dtype×shape 自洽（(end-start)==count*itemsize）。
任何一项失败 → 关文件并抛带原因的 ValueError，不进入加载路径。
校验在打开时执行一次，读路径（_read_tensor）零开销。

## 测试（_diag/_p1_008_st.py）
    [OK] 正常文件加载 PASS（save/load roundtrip 零回归）
    [OK] 损坏 header 显式 ValueError（无法解析）
    [OK] 数据区截断显式 ValueError（完整性校验失败：数据越界）
    [OK] 字节数不自洽显式 ValueError（offsets≠shape×itemsize）
    PASS: P1-008 safetensors 损坏文件显式报错，不再静默加载垃圾张量

## 回归
正常文件 roundtrip PASS；报错路径均先关闭文件句柄，无泄漏。
