# B5 逐层对照报告（官方 torch vs 自研 runtime）

- 模型: gan1_e50_s4100.pth (v2, sr=40000, upp=400, n_spk=109)
- 音频: 校验\切片\输入原音频_60-90s.wav (30 s, 16k, std=0.1073, max=0.9027)
- 官方: transformers 4.49 HubertModel(eager,f32) + SynthesizerTrnMs768NSFsid(f32, load_state_dict)
- 自研: runtime HuBERT v2 + SynthesizerTrn（numpy 后端, RVC_BACKEND=numpy）
- 随机项: seed=42 生成 nz/ns 注入两侧

## 逐层对照表

| 层 | maxdiff | mean_abs(ref) | 判定(tol) | 备注 |
|---|---|---|---|---|
| A1.hubert_raw_vs_ours_raw | 5.12451e-05 | 0.211577 | PASS | 同输入(原始音频): 模型实现一致性 |
| A1b.hubert_norm_vs_ours_norm | 0.000508308 | 0.211599 | PASS | 同输入(normalize): 模型实现一致性 |
| A2.hubert_official_raw_vs_ours_raw | 5.12451e-05 | 0.211577 | PASS | 官方 raw vs 自研 raw（B5 修复后 pipeline 语义） |
| A3.pipeline_actual(self=raw, official=raw) | 5.12451e-05 | 0.211577 | PASS | 端到端 pipeline 输入一致性(自研 raw vs 官方 raw) |
| C.wn_reduce.dec.ups.0 | 0 | 0.00261086 | PASS | torch _weight_norm(v,g,0) vs 自研 _deweight_norm（手动复算，不依赖 forward） |
| C.wn_load.dec.ups.0.weight_v | 0 | 0.00261086 | PASS | torch weight_v vs checkpoint（load_state_dict 生效性） |
| C.wn_reduce.dec.ups.1 | 0 | 0.00379336 | PASS | torch _weight_norm(v,g,0) vs 自研 _deweight_norm（手动复算，不依赖 forward） |
| C.wn_load.dec.ups.1.weight_v | 0 | 0.00379336 | PASS | torch weight_v vs checkpoint（load_state_dict 生效性） |
| C.wn_reduce.dec.ups.2 | 0 | 0.00863052 | PASS | torch _weight_norm(v,g,0) vs 自研 _deweight_norm（手动复算，不依赖 forward） |
| C.wn_load.dec.ups.2.weight_v | 0 | 0.00863052 | PASS | torch weight_v vs checkpoint（load_state_dict 生效性） |
| C.wn_reduce.dec.ups.3 | 0 | 0.0116055 | PASS | torch _weight_norm(v,g,0) vs 自研 _deweight_norm（手动复算，不依赖 forward） |
| C.wn_load.dec.ups.3.weight_v | 0 | 0.0116055 | PASS | torch weight_v vs checkpoint（load_state_dict 生效性） |
| B1.g_embed | 0 | 0.457882 | PASS |  |
| B2.enc_p.embed_out | 9.53674e-07 | 0.559008 | PASS | emb_phone+emb_pitch |
| B3.enc_p.x*sqrt | 1.33514e-05 | 7.74584 | PASS |  |
| B4.enc_p.x_lrelu | 1.33514e-05 | 7.62513 | PASS |  |
| B5.enc_p.encoder_out | 1.43051e-06 | 0.0772483 | PASS |  |
| B6.enc_p.proj.m | 1.84774e-06 | 0.131462 | PASS |  |
| B7.enc_p.proj.logs | 1.54972e-06 | 0.81233 | PASS |  |
| B8.z_p | 1.90735e-05 | 0.310352 | PASS |  |
| B9.flow.reverse.z | 1.71661e-05 | 0.431255 | PASS |  |
| B10.sine_har | 8.6522e-05 | 0.0521917 | PASS |  |
| B11.dec.wav(o) | 0.00325093 | 0.0746005 | **FAIL** | tanh 输出 |
| D.mask: p_len(raw)=3000, feats_len=1499, mask_tail_zeros=官方 False 自研 0(全1) |

## 结论

**第一个明显偏差层: B11.dec.wav(o)**（maxdiff=0.00325093 > tol=0.001）

dec wav maxdiff = 0.00325093

（详见下方分析文本）
