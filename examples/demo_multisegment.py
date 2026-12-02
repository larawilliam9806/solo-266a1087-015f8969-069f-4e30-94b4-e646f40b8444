"""多段重算演示：通过 /train/compare 对比不同留存层选择。

对同一份种子与批次，依次用多组 keep_layers 调用对比接口（或 --local 直接
调用引擎），打印：

* 每批字节峰值列表与取最大值后的 peak_activation_bytes；
* full / checkpoint 的累计重算次数与节省字节；
* 逐批损失、最终权重的按位一致性。

多段场景示例：
    keep_layers=[2]   -> 段 (2,4] 重算 3/4（+输出层 5），段 (0,2] 重算 1
    keep_layers=[1,3] -> 段 (3,4] 重算 4（+层 5），段 (1,3] 重算 2
    keep_layers=[2,4]  -> 段 (2,4] 重算 3（+层 5），段 (0,2] 重算 1

用法：
    python examples/demo_multisegment.py            # 走 HTTP（需先启动服务）
    python examples/demo_multisegment.py --local    # 直接调用引擎
    python examples/demo_multisegment.py --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

KEEP_CHOICES = [[], [2], [1, 3], [2, 4], [1, 2, 3, 4, 5]]


def build_payload(seed: int = 20261202, n_batches: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    batches = []
    for i in range(n_batches):
        batch_size = 16 + 2 * i  # 各批行数不同，验证逐批峰值取最大
        batches.append({
            "x": rng.normal(size=(batch_size, 12)).tolist(),
            "y": rng.integers(0, 5, size=batch_size).tolist(),
        })
    return {
        "seed": seed,
        "batches": batches,
        "hidden_sizes": [32, 32, 32, 32],
        "num_classes": 5,
        "keep_prob": 0.5,
        "learning_rate": 0.05,
    }


def _print_row(keep: list[int], full: dict, ckpt: dict, equal_loss: bool,
                equal_weights: bool) -> None:
    saved = full["peak_activation_bytes"] - ckpt["peak_activation_bytes"]
    extra_rc = ckpt["recompute_count"] - full["recompute_count"]
    segments = _describe_segments(keep)
    print(f"\n● keep_layers={keep if keep else '[]（不留层）'}  分段: {segments}")
    print(f"  full       peak={full['peak_activation_bytes']:>8d} B "
          f"per_batch={full.get('peak_bytes_per_batch')} recompute={full['recompute_count']}")
    print(f"  checkpoint peak={ckpt['peak_activation_bytes']:>8d} B "
          f"per_batch={ckpt.get('peak_bytes_per_batch')} recompute={ckpt['recompute_count']}")
    print(f"  saved={saved:>8d} B ({saved / max(full['peak_activation_bytes'], 1):.1%})"
          f"  extra_recomputations={extra_rc}")
    print(f"  bitwise_equal: losses={equal_loss} weights={equal_weights}")


def _describe_segments(keep: list[int]) -> str:
    kept = set(keep)
    boundaries = sorted({0, *(k for k in kept if 1 <= k <= 4), 4})
    parts = []
    for i in range(len(boundaries) - 1):
        s, t = boundaries[i], boundaries[i + 1]
        rc = [l for l in range(s + 1, t + 1) if l not in kept]
        if t == 4 and 5 not in kept:
            rc.append(5)  # 输出层在顶段重算（rc_z5）
        parts.append(f"({s},{t}]重算{rc if rc else '无'}")
    if 5 in kept:
        parts.append("层5留存(a5)")
    return "；".join(parts)


def run_local(payload: dict) -> None:
    from app.model import train

    engine_batches = [
        {"x": np.asarray(b["x"]), "y": np.asarray(b["y"])}
        for b in payload["batches"]
    ]
    common = {k: v for k, v in payload.items() if k != "batches"}
    full = train(batches=engine_batches, mode="full", keep_layers=None, **common)
    full_dict = {
        "peak_activation_bytes": full.peak_bytes,
        "peak_bytes_per_batch": full.peak_bytes_per_batch,
        "recompute_count": full.recompute_count,
        "losses": full.losses,
        "final_weights": full.weights,
    }
    print("=== 多段重算本地引擎演示（seed=%s, %d 批）===" %
          (payload["seed"], len(payload["batches"])))
    for keep in KEEP_CHOICES:
        ck = train(batches=engine_batches, mode="checkpoint",
                   keep_layers=keep, **common)
        ck_dict = {
            "peak_activation_bytes": ck.peak_bytes,
            "peak_bytes_per_batch": ck.peak_bytes_per_batch,
            "recompute_count": ck.recompute_count,
            "losses": ck.losses,
            "final_weights": ck.weights,
        }
        equal_loss = np.array_equal(np.asarray(full.losses), np.asarray(ck.losses))
        equal_w = all(
            np.array_equal(np.asarray(p1["W"]), np.asarray(p2["W"]))
            and np.array_equal(np.asarray(p1["b"]), np.asarray(p2["b"]))
            for p1, p2 in zip(full.weights, ck.weights)
        )
        _print_row(keep, full_dict, ck_dict, equal_loss, equal_w)


def run_http(payload: dict, url: str) -> None:
    import httpx

    print(f"=== 多段重算 API 演示：POST {url}/train/compare ===")
    with httpx.Client(base_url=url, timeout=60) as http:
        health = http.get("/health")
        health.raise_for_status()
        print("health:", health.json())
        for keep in KEEP_CHOICES:
            body_payload = {**payload, "keep_layers": keep}
            resp = http.post("/train/compare", json=body_payload)
            resp.raise_for_status()
            body = resp.json()
            _print_row(
                keep, body["full"], body["checkpoint"],
                body["losses_bitwise_equal"], body["weights_bitwise_equal"],
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="直接调用引擎，不走 HTTP")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    payload = build_payload()
    if args.local:
        run_local(payload)
    else:
        run_http(payload, args.url)


if __name__ == "__main__":
    main()
