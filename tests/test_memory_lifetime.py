"""内存生命周期与字节峰值口径的回归测试。

这些用例直接对应修复目标：

1. 峰值按「单批内实际同时存活的激活与 Dropout 掩码」计字节，包含该批输入
   与重算暂存，同一数组只计一次，逐批取最大值（:func:`expected_batch_peak`
   是独立于引擎的口径公式）；
2. 用 weakref 审计跟踪器：修复后 tracker 账本峰值必须等于进程内真实存活的
   激活/掩码字节峰值——旧实现里上一段暂存被循环局部字典滞留、tracker 却
   已注销，两者会出现缺口；
3. 反传每段结束 ``_SegmentScratch.close`` 释放本段暂存；
4. 指定留存的 ``a_l`` / ``z_l`` 跨段引用同一数组；
5. /train 与 /train/compare 的 per-batch 峰值与节省量口径正确。
"""

from __future__ import annotations

import weakref

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.model as model_mod
from app.main import app
from app.memory import MemoryTracker
from app.model import (
    NUM_WEIGHT_LAYERS,
    _SegmentScratch,
    _draw_mask,
    _init_params,
    _recompute_segment,
    train,
)

client = TestClient(app)


# --------------------------------------------------------------------------- #
# 独立口径公式：按题目描述的生命周期手工推导每批高水位
# --------------------------------------------------------------------------- #
def expected_batch_peak(batch_size: int, dims: list[int], keep: set[int]) -> int:
    """返回单批的激活+掩码字节高水位（float64，每元素 8 字节）。

    dims = [d0(输入), d1..d4(四个隐藏层), d5(类别数)]。
    事件模型与规定的生命周期一致：掩码整批存活；前向中 z_l/a_l 同时存在的
    瞬间取最大；反传每段重算暂存只在本段存活；顶层未留存输出有 rc_z5。
    """
    d = dims
    unit = 8 * batch_size  # 每个「宽度单位」对应的字节数

    mask_width = sum(d[1:5])                                  # m1..m4
    persistent = (
        mask_width
        + d[0]                                                # a0 输入
        + sum(2 * d[l] for l in range(1, 5) if l in keep)     # 留存 z_l+a_l
        + (d[5] if 5 in keep else 0)                          # 留存输出 a5=logits
    )

    candidates = []

    # 前向：隐藏层 l 刚分配完 a_l 时，z_l 与 a_l 共存，且 a_{l-1} 尚未释放
    for l in range(1, 5):
        kept_above = sum(2 * d[k] for k in range(1, l) if k in keep)
        predecessor = d[l - 1] if (l >= 2 and (l - 1) not in keep) else 0
        candidates.append(mask_width + d[0] + kept_above + predecessor + 2 * d[l])

    # 前向：输出层 logits 分配瞬间（a4 仍在，输出数组 d5 计入一次）
    candidates.append(
        mask_width
        + d[0]
        + sum(2 * d[k] for k in range(1, 5) if k in keep)
        + (d[4] if 4 not in keep else 0)
        + d[5]
    )

    # 反传分段：边界 {0, 留存隐藏层, 4}，每段重算层的 z/a 对同时存活
    boundaries = sorted({0, *(k for k in keep if 1 <= k <= 4), 4})
    for i in range(len(boundaries) - 1):
        start, top = boundaries[i], boundaries[i + 1]
        recomputed = [l for l in range(start + 1, top + 1) if l not in keep]
        segment_peak = persistent + sum(2 * d[l] for l in recomputed)
        if top == 4 and 5 not in keep:
            segment_peak += d[5]                             # 顶段 rc_z5
        candidates.append(segment_peak)

    return max(candidates) * unit


def _make_varying_batches(seed=11):
    rng = np.random.default_rng(seed)
    dims = [7, 14, 12, 12, 10, 5]
    sizes = [12, 13, 14]
    batches = [
        {"x": rng.normal(size=(b, dims[0])),
         "y": rng.integers(0, dims[5], size=b)}
        for b in sizes
    ]
    return batches, dims, sizes


KEEP_CHOICES = [
    [], [1], [2], [3], [4], [5],
    [1, 2], [2, 3], [3, 4], [2, 4], [1, 3], [1, 5], [2, 5],
    [1, 2, 3], [2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4, 5],
]


@pytest.mark.parametrize("keep", KEEP_CHOICES)
def test_checkpoint_peak_matches_independent_formula(keep):
    batches, dims, sizes = _make_varying_batches()
    res = train(
        batches=batches, seed=777, mode="checkpoint", keep_layers=keep,
        hidden_sizes=dims[1:5], num_classes=dims[5],
        keep_prob=0.6, learning_rate=0.03,
    )
    expected_per_batch = [
        expected_batch_peak(b, dims, set(keep)) for b in sizes
    ]
    assert res.peak_bytes_per_batch == expected_per_batch
    assert res.peak_bytes == max(expected_per_batch)
    # 重算次数口径不变：每批 5 - 留存层数，跨 3 批累计
    assert res.recompute_count == 3 * (NUM_WEIGHT_LAYERS - len(set(keep)))


def test_full_peak_also_reports_per_batch_max():
    batches, dims, sizes = _make_varying_batches()
    res = train(
        batches=batches, seed=777, mode="full", keep_layers=None,
        hidden_sizes=dims[1:5], num_classes=dims[5],
        keep_prob=0.6, learning_rate=0.03,
    )
    # full：每批峰值即前向结束时 a0..a4 + z1..z5 + m1..m4
    expected = []
    for b in sizes:
        width_sum = (
            sum(dims[:-1])       # a0..a4
            + sum(dims[1:])      # z1..z5
            + sum(dims[1:-1])    # m1..m4
        )
        expected.append(b * 8 * width_sum)
    assert res.peak_bytes_per_batch == expected
    assert res.peak_bytes == max(expected)


# --------------------------------------------------------------------------- #
# Weakref 真实存活审计：tracker 账本必须等于进程内真实同时存活字节
# --------------------------------------------------------------------------- #
class _LivenessAuditTracker(MemoryTracker):
    """登记每个激活数组的 weakref 与所属批次纪元，事件点快照真实存活字节。"""

    def __init__(self):
        super().__init__()
        self.epoch = 0
        self._refs: dict[int, weakref.ref] = {}
        self._meta: dict[int, tuple[int, int]] = {}  # id -> (epoch, nbytes)
        self.true_peak = 0

    def reset_batch(self):
        super().reset_batch()
        self.epoch += 1

    def _true_bytes_current_epoch(self) -> int:
        total = 0
        for aid, (ep, nbytes) in list(self._meta.items()):
            if ep != self.epoch:
                continue
            ref = self._refs.get(aid)
            if ref is not None and ref() is not None:
                total += nbytes
        return total

    def allocate(self, name, arr):
        out = super().allocate(name, arr)
        self._refs[id(arr)] = weakref.ref(arr)
        self._meta[id(arr)] = (self.epoch, int(arr.nbytes))
        self.true_peak = max(self.true_peak, self._true_bytes_current_epoch())
        return out

    def free(self, name):
        super().free(name)
        self.true_peak = max(self.true_peak, self._true_bytes_current_epoch())


@pytest.mark.parametrize("keep", [[], [2], [3], [4], [5], [2, 4], [1, 3],
                                  [1, 2], [2, 3, 4]])
def test_tracker_peak_equals_true_concurrent_liveness(monkeypatch, keep):
    batches, dims, _ = _make_varying_batches(seed=21)
    audit_holder: dict = {}

    def factory():
        tracker = _LivenessAuditTracker()
        audit_holder["t"] = tracker
        return tracker

    monkeypatch.setattr(model_mod, "MemoryTracker", factory)
    res = train(
        batches=batches, seed=99, mode="checkpoint", keep_layers=keep,
        hidden_sizes=dims[1:5], num_classes=dims[5],
        keep_prob=0.5, learning_rate=0.01,
    )
    audit = audit_holder["t"]
    # 修复前：多段配置下审计峰值会显著高于 res.peak_bytes（上一段暂存滞留）；
    # 修复后二者必须逐字节相等。
    assert audit.true_peak == res.peak_bytes
    assert audit.true_peak == max(res.peak_bytes_per_batch)


def test_segment_scratch_close_releases_rc_arrays():
    tracker = MemoryTracker()
    scratch = _SegmentScratch(tracker)
    z = tracker.allocate("rc_z1", np.empty((4, 8), dtype=np.float64))
    a = tracker.allocate("rc_a1", np.empty_like(z))
    scratch.z[1] = z
    scratch.a[1] = a
    scratch.recomputed.append(1)
    z_ref, a_ref = weakref.ref(z), weakref.ref(a)

    scratch.close()
    del z, a  # 测试局部是最后两个强引用之一（另一个已随字典清空/tracker 注销）

    assert z_ref() is None
    assert a_ref() is None
    assert tracker.current_bytes == 0
    assert scratch.z == {} and scratch.a == {} and scratch.recomputed == []


def test_kept_arrays_are_reused_same_object_across_segments():
    """keep={2} 形成 (2,4] 与 (0,2] 两个段，层 2 的 z2/a2 必须是同一数组。"""
    rng = np.random.default_rng(0)
    dims = [6, 8, 8, 8, 8, 3]
    params = _init_params(dims, rng)
    X = rng.normal(size=(5, dims[0]))
    y = rng.integers(0, dims[5], size=5)
    masks = [_draw_mask(rng, (X.shape[0], dims[l]), 0.5) for l in range(1, 5)]

    tracker = MemoryTracker()
    for l, mask in enumerate(masks, start=1):
        tracker.allocate(f"m{l}", mask)
    a0 = tracker.allocate("a0", X)
    z2 = tracker.allocate("z2", np.empty((5, dims[2]), dtype=np.float64))
    a2 = tracker.allocate("a2", np.empty((5, dims[2]), dtype=np.float64))

    # 顶段 (2,4]：从留存层 2 出发重算 3、4
    top_scratch = _SegmentScratch(tracker)
    n_top = _recompute_segment(X, 2, 4, params, masks, tracker, top_scratch)
    assert n_top == 2
    assert top_scratch.a[2] is a2
    assert top_scratch.z[2] is z2
    rc3_a_ref = weakref.ref(top_scratch.a[3])
    top_scratch.close()
    assert rc3_a_ref() is None  # 段末暂存已释放

    # 底段 (0,2]：重算层 1，段顶层 2 复用同一 z2/a2
    bottom_scratch = _SegmentScratch(tracker)
    n_bottom = _recompute_segment(X, 0, 2, params, masks, tracker, bottom_scratch)
    assert n_bottom == 1
    assert bottom_scratch.a[0] is a0
    assert bottom_scratch.a[2] is a2
    assert bottom_scratch.z[2] is z2
    bottom_scratch.close()


def test_checkpoint_batch_multi_segment_end_to_end_lifetime():
    """直接跑一批 keep=[2] 的完整反传：结果正确且批末 tracker 无遗留。"""
    rng = np.random.default_rng(5)
    dims = [6, 10, 10, 10, 10, 4]
    params = _init_params(dims, rng)
    X = rng.normal(size=(7, dims[0]))
    y = rng.integers(0, dims[5], size=7)
    masks = [_draw_mask(rng, (X.shape[0], dims[l]), 0.5) for l in range(1, 5)]
    tracker = MemoryTracker()
    for l, mask in enumerate(masks, start=1):
        tracker.allocate(f"m{l}", mask)

    loss, grads, count = model_mod._checkpoint_batch(
        X, y, params, masks, {2}, tracker
    )
    assert np.isfinite(loss)
    assert count == 4  # 未留存层 1、3、4、5 各重算一次
    assert all(g is not None for g in grads)
    # 所有段结束后：只剩整批掩码与留存的 a0/z2/a2
    assert set(tracker.alive_names()) == {"m1", "m2", "m3", "m4", "a0", "z2", "a2"}
    assert tracker.current_bytes > 0


# --------------------------------------------------------------------------- #
# API：compare 多段重算与节省量
# --------------------------------------------------------------------------- #
def _api_payload(keep):
    rng = np.random.default_rng(2026)
    batches = []
    for b in (8, 10):
        batches.append({
            "x": rng.normal(size=(b, 9)).tolist(),
            "y": rng.integers(0, 4, size=b).tolist(),
        })
    return {
        "seed": 31,
        "batches": batches,
        "keep_layers": keep,
        "hidden_sizes": [12, 12, 12, 12],
        "num_classes": 4,
        "keep_prob": 0.5,
        "learning_rate": 0.02,
    }


@pytest.mark.parametrize("keep", [[2], [1, 3], [2, 4], [1, 2, 3, 4, 5]])
def test_compare_api_multi_segment_peaks_and_savings(keep):
    resp = client.post("/train/compare", json=_api_payload(keep))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["losses_bitwise_equal"] is True
    assert body["weights_bitwise_equal"] is True

    full, ckpt = body["full"], body["checkpoint"]
    assert full["recompute_count"] == 0
    n_batches = 2
    assert ckpt["recompute_count"] == n_batches * (NUM_WEIGHT_LAYERS - len(keep))
    assert body["extra_recomputations"] == ckpt["recompute_count"]

    # per-batch 峰值列表与最大值一致
    assert len(ckpt["peak_bytes_per_batch"]) == n_batches
    assert ckpt["peak_activation_bytes"] == max(ckpt["peak_bytes_per_batch"])
    assert len(full["peak_bytes_per_batch"]) == n_batches
    assert full["peak_activation_bytes"] == max(full["peak_bytes_per_batch"])

    # 节省量严格由两个峰值相减得到
    assert body["peak_bytes_saved"] == (
        full["peak_activation_bytes"] - ckpt["peak_activation_bytes"]
    )
    if len(keep) < NUM_WEIGHT_LAYERS:
        # 存在未留存层时，选择性留存必须确实省字节
        assert body["peak_bytes_saved"] > 0
    else:
        # 全部留存时 checkpoint 与 full 的存活集合相同，节省为 0
        assert body["peak_bytes_saved"] == 0


def test_train_api_exposes_per_batch_peaks():
    resp = client.post("/train", json={
        **_api_payload([2]), "mode": "checkpoint",
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["peak_bytes_per_batch"]) == 2
    assert body["peak_activation_bytes"] == max(body["peak_bytes_per_batch"])
