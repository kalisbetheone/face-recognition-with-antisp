"""
FAS Model FLOPs / MACs / Params Calculator (thop version)
==========================================================
Su dung onnx2torch + thop de tinh FLOPs chinh xac cho model ONNX FAS.

Pipeline:
  1. Load ONNX model
  2. Convert sang PyTorch via onnx2torch
  3. Dung thop.profile() de dem FLOPs/MACs/Params

Cai dat:
    pip install thop onnx2torch onnx

Usage:
    python scripts/calc_flops.py
    python scripts/calc_flops.py --model models/fas/dualstream_fas_v3.onnx
    python scripts/calc_flops.py --input-size 256
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def format_number(n: float) -> str:
    """Format so thanh dang doc duoc (K, M, G, T)."""
    if n >= 1e12:
        return f"{n / 1e12:.2f} T"
    elif n >= 1e9:
        return f"{n / 1e9:.2f} G"
    elif n >= 1e6:
        return f"{n / 1e6:.2f} M"
    elif n >= 1e3:
        return f"{n / 1e3:.2f} K"
    return f"{n:.0f}"


def calc_thop(model_path: str, input_size: int = 256) -> dict:
    """
    Convert ONNX -> PyTorch, dung thop.profile() de tinh FLOPs.

    Returns:
        dict: total_flops, total_macs, total_params, per_layer
    """
    import torch
    import onnx
    from onnx2torch import convert
    from thop import profile, clever_format
    from thop.vision.basic_hooks import (
        count_convNd,
        count_bn,
        count_linear,
        count_softmax,
    )

    print("  [1/3] Loading ONNX model...")
    onnx_model = onnx.load(model_path)

    print("  [2/3] Converting ONNX -> PyTorch via onnx2torch...")
    torch_model = convert(onnx_model)
    torch_model.eval()

    # Move to CPU for counting
    device = torch.device("cpu")
    torch_model = torch_model.to(device)

    # Create dummy input matching ONNX input shape
    # Default: (1, 3, 256, 256) RGB float32, ImageNet normalized
    dummy_input = torch.randn(1, 3, input_size, input_size, device=device)

    print("  [3/3] Running thop.profile()...")
    macs, params = profile(torch_model, inputs=(dummy_input,), verbose=False)

    # FLOPs = 2 * MACs (1 MAC = 1 multiply + 1 add = 2 FLOPs)
    flops = macs * 2

    # --- Per-layer breakdown ---
    per_layer = []
    hooks = []
    layer_macs = {}

    def make_hook(name):
        def hook_fn(module, input, output):
            try:
                m, p = profile(module, inputs=input, verbose=False)
                layer_macs[name] = {"macs": m, "params": p, "type": type(module).__name__}
            except Exception:
                pass
        return hook_fn

    # Register hooks on all leaf modules
    for name, module in torch_model.named_modules():
        if len(list(module.children())) == 0:  # leaf module
            h = module.register_forward_hook(make_hook(name))
            hooks.append(h)

    # Run forward pass to collect per-layer data
    with torch.no_grad():
        torch_model(dummy_input)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Build per_layer list
    for name, info in layer_macs.items():
        if info["macs"] > 0:
            per_layer.append({
                "name": name,
                "type": info["type"],
                "macs": info["macs"],
                "flops": info["macs"] * 2,
                "params": info["params"],
            })

    per_layer.sort(key=lambda x: -x["macs"])

    return {
        "total_flops": flops,
        "total_macs": macs,
        "total_params": params,
        "per_layer": per_layer,
    }


def calc_onnx_fallback(model_path: str) -> dict:
    """
    Fallback: dem FLOPs truc tiep tu ONNX graph (khong can PyTorch).
    Dung khi onnx2torch khong convert duoc.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(model_path)
    graph = model.graph

    # Build shape map
    shape_map = {}
    param_map = {}
    total_params = 0

    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        param_map[init.name] = arr
        shape_map[init.name] = list(arr.shape)
        total_params += arr.size

    for inp in graph.input:
        if inp.name not in shape_map:
            dims = []
            for d in inp.type.tensor_type.shape.dim:
                dims.append(d.dim_value if d.dim_value > 0 else 1)
            shape_map[inp.name] = dims

    for vi in graph.value_info:
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else 1)
        shape_map[vi.name] = dims

    for out in graph.output:
        dims = []
        for d in out.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else 1)
        shape_map[out.name] = dims

    try:
        from onnx import shape_inference
        inferred = shape_inference.infer_shapes(model)
        for vi in inferred.graph.value_info:
            if vi.name not in shape_map:
                dims = []
                for d in vi.type.tensor_type.shape.dim:
                    dims.append(d.dim_value if d.dim_value > 0 else 1)
                shape_map[vi.name] = dims
    except Exception:
        pass

    total_flops = 0
    per_op_type = defaultdict(int)

    for node in graph.node:
        op = node.op_type
        flops = 0

        try:
            if op == "Conv":
                W = param_map.get(node.input[1])
                if W is not None:
                    cout, cin_g, kh, kw = W.shape
                    out_shape = shape_map.get(node.output[0])
                    if out_shape and len(out_shape) == 4:
                        _, _, oh, ow = out_shape
                    else:
                        in_shape = shape_map.get(node.input[0], [1, 3, 256, 256])
                        oh, ow = in_shape[2], in_shape[3]
                    groups = 1
                    for attr in node.attribute:
                        if attr.name == "group":
                            groups = attr.i
                    flops = 2 * kh * kw * cin_g * cout * oh * ow
                    if len(node.input) > 2 and node.input[2] in param_map:
                        flops += cout * oh * ow

            elif op in ("Gemm", "MatMul"):
                if len(node.input) >= 2:
                    A_shape = shape_map.get(node.input[0])
                    B_shape = shape_map.get(node.input[1])
                    if A_shape and B_shape:
                        if len(A_shape) >= 2 and len(B_shape) >= 2:
                            M = A_shape[-2]
                            K = A_shape[-1]
                            N = B_shape[-1]
                            batch = 1
                            for d in A_shape[:-2]:
                                batch *= d
                            flops = 2 * batch * M * K * N

            elif op == "BatchNormalization":
                in_shape = shape_map.get(node.input[0])
                if in_shape:
                    flops = 4 * int(np.prod(in_shape))

            elif op in ("Relu", "LeakyRelu", "PRelu", "Clip", "Sigmoid",
                         "Tanh", "HardSwish", "HardSigmoid", "Silu", "Gelu"):
                in_shape = shape_map.get(node.input[0])
                if in_shape:
                    flops = int(np.prod(in_shape))
                    if op in ("Sigmoid", "Tanh", "Silu", "Gelu", "HardSwish"):
                        flops *= 4

            elif op in ("Add", "Sub", "Mul", "Div"):
                out_shape = shape_map.get(node.output[0])
                if out_shape:
                    flops = int(np.prod(out_shape))

            elif op in ("GlobalAveragePool", "AveragePool", "MaxPool", "ReduceMean"):
                in_shape = shape_map.get(node.input[0])
                if in_shape:
                    flops = int(np.prod(in_shape))

            elif op == "Softmax":
                in_shape = shape_map.get(node.input[0])
                if in_shape:
                    flops = 5 * int(np.prod(in_shape))

            elif op == "LayerNormalization":
                in_shape = shape_map.get(node.input[0])
                if in_shape:
                    flops = 5 * int(np.prod(in_shape))

            elif op == "Resize":
                out_shape = shape_map.get(node.output[0])
                if out_shape:
                    flops = 4 * int(np.prod(out_shape))

        except Exception:
            pass

        total_flops += flops
        per_op_type[op] += flops

    total_macs = total_flops // 2

    return {
        "total_flops": total_flops,
        "total_macs": total_macs,
        "total_params": total_params,
        "per_layer": [],  # no per-layer detail in fallback
        "_per_op_type": dict(per_op_type),
        "_method": "onnx_graph_analysis",
    }


def print_report(result: dict, model_path: str, method: str):
    """In bao cao chi tiet."""
    print(f"\n{'='*65}")
    print(f"  FAS MODEL COMPLEXITY ANALYSIS")
    print(f"{'='*65}")
    print(f"\n  Model:  {model_path}")
    print(f"  Method: {method}")

    print(f"\n  {'='*55}")
    print(f"  | {'Metric':<30s} | {'Value':>20s} |")
    print(f"  {'='*55}")
    print(f"  | {'Total FLOPs':<30s} | {format_number(result['total_flops']):>20s} |")
    print(f"  | {'Total MACs':<30s} | {format_number(result['total_macs']):>20s} |")
    print(f"  | {'Total Parameters':<30s} | {format_number(result['total_params']):>20s} |")

    param_bytes = result['total_params'] * 4
    print(f"  | {'Model Size (FP32)':<30s} | {format_number(param_bytes) + 'B':>20s} |")
    print(f"  {'='*55}")

    # Per-layer breakdown (thop method)
    per_layer = result.get("per_layer", [])
    if per_layer:
        # Aggregate by layer type
        type_macs = defaultdict(float)
        for layer in per_layer:
            type_macs[layer["type"]] += layer["macs"]

        total_macs = result["total_macs"]
        sorted_types = sorted(type_macs.items(), key=lambda x: -x[1])

        print(f"\n  MACs by Layer Type:")
        print(f"  {'-'*55}")
        print(f"  | {'Layer Type':<25s} | {'MACs':>12s} | {'%':>8s} |")
        print(f"  {'-'*55}")
        for ltype, macs in sorted_types:
            pct = macs / total_macs * 100 if total_macs > 0 else 0
            print(f"  | {ltype:<25s} | {format_number(macs):>12s} | {pct:>7.2f}% |")
        print(f"  {'-'*55}")

        # Top 15 heaviest layers
        top_n = per_layer[:15]
        print(f"\n  Top {len(top_n)} Heaviest Layers:")
        print(f"  {'-'*75}")
        print(f"  | {'#':>2s} | {'Name':<35s} | {'Type':<12s} | {'MACs':>12s} | {'Params':>6s} |")
        print(f"  {'-'*75}")
        for i, item in enumerate(top_n, 1):
            name = item["name"]
            if len(name) > 35:
                name = "..." + name[-32:]
            print(f"  | {i:>2d} | {name:<35s} | {item['type']:<12s} | {format_number(item['macs']):>12s} | {format_number(item['params']):>6s} |")
        print(f"  {'-'*75}")

    # Per op-type breakdown (fallback method)
    per_op = result.get("_per_op_type")
    if per_op:
        total = result["total_flops"]
        sorted_ops = sorted(per_op.items(), key=lambda x: -x[1])

        print(f"\n  FLOPs by ONNX Op Type:")
        print(f"  {'-'*55}")
        print(f"  | {'Op Type':<25s} | {'FLOPs':>12s} | {'%':>8s} |")
        print(f"  {'-'*55}")
        for op, flops in sorted_ops:
            pct = flops / total * 100 if total > 0 else 0
            print(f"  | {op:<25s} | {format_number(flops):>12s} | {pct:>7.2f}% |")
        print(f"  {'-'*55}")

    # Throughput estimates
    print(f"\n  Estimated Throughput (theoretical):")
    gpu_tflops = 5.0   # RTX 3050 ~5 TFLOPS FP32
    cpu_gflops = 50.0
    flops = result["total_flops"]
    gpu_ms = flops / (gpu_tflops * 1e12) * 1000
    cpu_ms = flops / (cpu_gflops * 1e9) * 1000
    print(f"    GPU (RTX 3050, ~5 TFLOPS):  {gpu_ms:.2f} ms/frame -> ~{1000/gpu_ms:.0f} FPS")
    print(f"    CPU (~50 GFLOPS):            {cpu_ms:.2f} ms/frame -> ~{1000/cpu_ms:.0f} FPS")
    print(f"    (Actual speed depends on memory bandwidth, not just compute)")

    print(f"\n{'='*65}\n")


def main():
    parser = argparse.ArgumentParser(description="FAS Model FLOPs Calculator (thop)")
    parser.add_argument(
        "--model", type=str,
        default=str(Path(__file__).resolve().parent.parent / "models" / "fas" / "dualstream_fas_v3.onnx"),
        help="Path to ONNX model",
    )
    parser.add_argument(
        "--input-size", type=int, default=256,
        help="Input spatial size (default: 256)",
    )
    parser.add_argument(
        "--method", type=str, choices=["auto", "thop", "onnx"], default="auto",
        help="Calculation method: thop (onnx2torch+thop), onnx (graph analysis), auto (try thop first)",
    )
    args = parser.parse_args()

    model_path = args.model
    if not Path(model_path).exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)

    print(f"\nAnalyzing: {model_path}")
    print(f"  Input size: (1, 3, {args.input_size}, {args.input_size})")

    result = None
    method_used = ""

    # --- Try thop method ---
    if args.method in ("auto", "thop"):
        try:
            print(f"\n--- Method: onnx2torch + thop ---")
            result = calc_thop(model_path, args.input_size)
            method_used = "onnx2torch + thop"
            print("  Done!")
        except ImportError as e:
            missing = str(e)
            print(f"\n  [WARN] Missing library: {missing}")
            print(f"         Install: pip install thop onnx2torch torch")
            if args.method == "thop":
                sys.exit(1)
        except Exception as e:
            print(f"\n  [WARN] thop method failed: {e}")
            if args.method == "thop":
                raise

    # --- Fallback to ONNX graph analysis ---
    if result is None:
        print(f"\n--- Fallback: ONNX graph analysis ---")
        result = calc_onnx_fallback(model_path)
        method_used = "ONNX graph analysis (fallback)"
        print("  Done!")

    print_report(result, model_path, method_used)


if __name__ == "__main__":
    main()
