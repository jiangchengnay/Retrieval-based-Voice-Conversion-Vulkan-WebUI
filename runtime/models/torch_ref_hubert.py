# -*- coding: utf-8 -*-
"""HuBERT torch 参考推理（对照用，须在 .tmp_torch_venv 中运行）。

用法：``<venv>/python.exe runtime/models/torch_ref_hubert.py <model_dir> <out.npz>``

功能：
    用 ``transformers==4.49.0`` 的 ``HubertModel.from_pretrained`` 对同一段
    已归一化输入做完整推理（eval 模式、无 mask），保存如下中间结果供
    tests_hubert.py 分块归因：
        x        [16000] 输入（整段 LayerNorm 后，float32）
        feat     conv 栈输出 [1, L, 512]（transpose 后）
        proj     feature_projection 输出 [1, L, 768]
        hs_all   13 × [1, L, 768]（encoder 入口 + 12 层输出，对应
                 output_hidden_states 语义）
        v2       last_hidden_state [1, L, 768]
        v1       hidden_states[9] @ final_proj [1, L, 256]
                 （HubertModelWithFinalProj 的 v1 语义：第 9 层
                 （1-based）输出经 final_proj 投影到 256 维）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # projects/rvc-vulkan
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import HubertModel  # noqa: E402


def main():
    model_dir, out_npz = Path(sys.argv[1]), Path(sys.argv[2])
    model = HubertModel.from_pretrained(str(model_dir))
    model.eval()

    # 与 tests_hubert.gen_input 完全一致的输入构造
    x = np.random.RandomState(0).randn(16000).astype(np.float32)
    mean = x.mean()
    var = x.var()
    xn = ((x - mean) / np.sqrt(var + 1e-5)).astype(np.float32)

    with torch.no_grad():
        inp = torch.from_numpy(xn[None])
        out = model(inp, output_hidden_states=True, return_dict=True)
        feat = model.feature_extractor(inp).transpose(1, 2)  # [1,L,512]
        proj = model.feature_projection(feat)  # [1,L,768]
        v2 = out.last_hidden_state  # [1,L,768]
        hs = out.hidden_states  # tuple 13 × [1,L,768]
        hs_all = torch.stack(list(hs), dim=0).cpu().numpy()
        # v1 = 第 9 层输出（索引 8 的层输出 -> torch hidden_states[9]）经 final_proj
        final_w = model.state_dict()
        # HubertModel 本身不含 final_proj，从 checkpoint 权重手动取
        sd = torch.load(str(Path(model_dir) / "pytorch_model.bin"), map_location="cpu")
        w9 = sd["final_proj.weight"].float()
        b9 = sd["final_proj.bias"].float()
        v1 = torch.nn.functional.linear(hs[9].float(), w9, b9)

    np.savez(
        str(out_npz),
        x=xn,
        feat=feat.cpu().numpy().astype(np.float32),
        proj=proj.cpu().numpy().astype(np.float32),
        hs_all=hs_all.astype(np.float32),
        v2=v2.cpu().numpy().astype(np.float32),
        v1=v1.cpu().numpy().astype(np.float32),
    )
    print(f"saved {out_npz}: L={feat.shape[1]}, v1 {v1.shape}, v2 {v2.shape}")


if __name__ == "__main__":
    main()