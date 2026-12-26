"""Export the trained autoencoder to ONNX, quantize to int8, and measure edge metrics.

    python -m src.export --machine fan --id id_00
Writes models/*.onnx and results/edge_<machine>_<id>.json (size, latency on 1 CPU thread, score drift).
"""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from . import config as C
from .features import log_mel
from .model import build_model, count_params


class MatMulExport(nn.Module):
    """Same math as DenseAE, but written with matmul so int8 dynamic quantization applies."""

    def __init__(self, ae):
        super().__init__()
        self.layers = nn.ModuleList(ae.net)

    def forward(self, x):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                x = torch.matmul(x, layer.weight.t()) + layer.bias
            elif isinstance(layer, nn.ReLU):
                x = torch.relu(x)
            elif isinstance(layer, nn.Identity):
                continue
            else:
                x = layer(x)
        return x


def make_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1      # simulate a weak single-core device
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_ms(sess, x, runs=100):
    name = sess.get_inputs()[0].name
    for _ in range(5):
        sess.run(None, {name: x})
    t = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {name: x})
    return (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--id", required=True, dest="machine_id")
    args = ap.parse_args()
    tag = f"{args.machine}_{args.machine_id}"

    ck = torch.load(C.MODELS_DIR / f"ae_{tag}.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ae = build_model(cfg["in_dim"], cfg["hidden"], cfg["bottleneck"])
    ae.load_state_dict(ck["state_dict"])
    ae.eval()
    param_count = count_params(ae)

    fp32_path = C.MODELS_DIR / f"ae_{tag}.onnx"
    int8_path = C.MODELS_DIR / f"ae_{tag}_int8.onnx"
    dummy = torch.randn(309, cfg["in_dim"])   # ~ one 10 s clip worth of vectors
    wrapper = MatMulExport(ae).eval()
    kwargs = dict(input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17)
    wrapper.eval()
    for p in wrapper.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, dummy, str(fp32_path), dynamo=False, **kwargs)
        except TypeError:      # older torch without the dynamo argument
            torch.onnx.export(wrapper, dummy, str(fp32_path), **kwargs)
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    rng = np.random.default_rng(C.SEED)
    x = rng.standard_normal((309, cfg["in_dim"])).astype(np.float32)
    s32, s8 = make_session(fp32_path), make_session(int8_path)
    y32 = s32.run(None, {"x": x})[0]
    y8 = s8.run(None, {"x": x})[0]
    drift = float(np.abs(((y32 - x) ** 2).mean() - ((y8 - x) ** 2).mean()))

    noise = np.random.randn(C.SR * 10).astype(np.float32) * 0.01
    t = time.perf_counter()
    for _ in range(10):
        log_mel(noise)
    feat_ms = (time.perf_counter() - t) / 10 * 1000

    result = {
        "parameters": param_count,
        "pytorch_ckpt_kb": round((C.MODELS_DIR / f"ae_{tag}.pt").stat().st_size / 1024, 1),
        "onnx_fp32_kb": round(fp32_path.stat().st_size / 1024, 1),
        "onnx_int8_kb": round(int8_path.stat().st_size / 1024, 1),
        "under_1mb": (int8_path.stat().st_size / 1024) < 1024,
        "model_latency_ms_per_10s_clip_fp32_1thread": round(latency_ms(s32, x), 3),
        "model_latency_ms_per_10s_clip_int8_1thread": round(latency_ms(s8, x), 3),
        "feature_extraction_ms_per_10s_clip": round(feat_ms, 2),
        "mean_score_drift_int8_vs_fp32_on_random_input": drift,
        "note": "Measured on a laptop CPU limited to 1 thread, not on a real edge device.",
    }
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR / f"edge_{tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()