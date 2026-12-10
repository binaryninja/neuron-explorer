import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explorer"))


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("flashinfer"), "requires CUDA and nvfp4 extra")
class QuantizedLinearTests(unittest.TestCase):
    def test_packed_values_and_scales(self):
        from nvfp4 import ModelOptLinear
        m = ModelOptLinear(128, 128, "NVFP4")
        m.packed_weight = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(32).reshape(128, 64)
        m.weight_scale = torch.full((128, 8), 2.0, device="cuda", dtype=torch.float8_e4m3fn)
        m.weight_scale_2 = torch.tensor(0.25, device="cuda")
        codes = m.packed_weight.long()
        values = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
        expected = values[torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)] * .5
        torch.testing.assert_close(m.weight.float(), expected)

    def test_nvfp4_gemm_matches_dequantized_operands(self):
        from flashinfer import fp4_quantize
        from nvfp4 import ModelOptLinear, swizzle_scales
        torch.manual_seed(42)
        w = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        multiplier = (448 * 6) / w.float().abs().max()
        qw, sw = fp4_quantize(w, multiplier, backend="cute-dsl", is_sf_swizzled_layout=False)
        _, swizzled = fp4_quantize(w, multiplier, backend="cute-dsl")
        torch.testing.assert_close(swizzle_scales(sw.reshape(128, 8)), swizzled.reshape(128, 8).view(torch.uint8))
        m = ModelOptLinear(128, 128, "NVFP4")
        m.packed_weight, m.weight_scale = qw, sw.reshape(128, 8).view(torch.float8_e4m3fn)
        m.weight_scale_2 = multiplier.reciprocal()
        x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
        m.input_scale = x.float().abs().max() / (448 * 6)
        m.prepare()
        qx, sx = fp4_quantize(x, m.input_scale.reciprocal(), backend="cute-dsl", is_sf_swizzled_layout=False)
        a = ModelOptLinear(128, 3, "NVFP4")
        a.packed_weight, a.weight_scale, a.weight_scale_2 = qx, sx.reshape(3, 8).view(torch.float8_e4m3fn), m.input_scale
        expected = a.weight.float() @ m.weight.float().T
        torch.testing.assert_close(m(x).float(), expected, rtol=.03, atol=.12)

    def test_fp8_single_token_and_batch(self):
        from nvfp4 import ModelOptLinear
        m = ModelOptLinear(128, 128, "FP8")
        m.packed_weight = torch.randn(128, 128, device="cuda").to(torch.float8_e4m3fn)
        m.weight_scale = torch.tensor(.5, device="cuda")
        m.input_scale = torch.tensor(.1, device="cuda")
        for rows in (1, 3, 16):
            x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
            qx = (x.float() / m.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * m.input_scale
            expected = qx @ m.weight.float().T
            torch.testing.assert_close(m(x).float(), expected, rtol=.02, atol=.08)

    def test_lazarus_logits_use_native_packed_head_with_a_gradient(self):
        from flashinfer import fp4_quantize
        from nvfp4 import ModelOptLinear
        from lazarus import LazarusLab
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
        torch.manual_seed(91)
        weight=torch.randn(128,128,device='cuda',dtype=torch.bfloat16)
        multiplier=(448*6)/weight.float().abs().max()
        packed,scales=fp4_quantize(weight,multiplier,backend='cute-dsl',is_sf_swizzled_layout=False)
        head=ModelOptLinear(128,128,'NVFP4')
        head.packed_weight=packed;head.weight_scale=scales.reshape(128,8).view(torch.float8_e4m3fn)
        head.weight_scale_2=multiplier.reciprocal();head.input_scale=torch.tensor(.002,device='cuda');head.prepare()
        norm=Qwen3_5RMSNorm(128,eps=1e-6).to(device='cuda',dtype=torch.bfloat16).requires_grad_(False)
        lab=LazarusLab(SimpleNamespace(model=SimpleNamespace(lm_head=head),lm=SimpleNamespace(norm=norm)),'/unused')
        lab.head=head.weight.detach();lab.gain=torch.ones(128,device='cuda');lab.eps=1e-6
        lab.head_chunk=0
        residual=torch.randn(3,128,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        normed=(residual.float()*torch.rsqrt(residual.float().square().mean(-1,keepdim=True)+lab.eps)).to(torch.bfloat16)
        expected=head(normed.detach()).float()
        actual=lab._logits(residual)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        actual.sum().backward()
        self.assertTrue(bool(torch.isfinite(residual.grad).all()))
        self.assertGreater(float(residual.grad.abs().sum()),0)


if __name__ == "__main__":
    unittest.main()
