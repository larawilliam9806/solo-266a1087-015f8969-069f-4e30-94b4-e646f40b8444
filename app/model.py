"""小型全连接网络的训练试跑引擎（纯 NumPy 实现）。

网络结构
--------
输入 -> [全连接 -> ReLU -> Dropout] x 4 -> 全连接 -> Softmax 交叉熵

* 共 5 个权重层（编号 1..5），层 1..4 为隐藏层（ReLU + Dropout），
  层 5 为输出层（logits + softmax 交叉熵）。
* Dropout 采用 inverted dropout：训练时掩码取值为 0/keep_prob。

两种激活留存模式
----------------
``full``：保留前向全部激活（含各层预激活 z、激活 a）和全部 dropout 掩码。
``checkpoint``：只保留输入与调用方指定层的反传前向状态（输出 a_l 与预激活
z_l；输出层留存物即 logits，z5 与 a5 是同一数组、只登记一次），掩码仍在
首次前向时一次性生成并整批保留；反传按留存边界分段，某段缺少的激活从前面
最近的留存层输出开始重算。

内存生命周期（与 MemoryTracker 账本严格一致）
-------------------------------------------
* 前向中未留存的激活用完即释放：未留存的 ``z_l`` 在 ``a_l`` 算出后立即
  free；未留存的 ``a_{l-1}`` 在被第 l 层消费后的当轮末尾 free；未留存的
  输出 logits ``z5`` 在首次前向结束时 free。
* 反传每一段持有一个 ``_SegmentScratch``：段内重算的 ``rc_z{l}`` /
  ``rc_a{l}`` 登记到 tracker，反传逐层用后即从 tracker 注销；**段末**
  :meth:`_SegmentScratch.close` 清空暂存字典、丢弃全部引用，本段暂存
  立即释放，绝不会滞留到下一段。
* 指定留存的 ``a_l`` / ``z_l`` 在前向只分配、登记一次，之后每个段都直接
  引用 tracker 中的**同一数组**，不复制、不重复计入字节。
* 字节峰值按「单批内实际同时存活的激活与掩码」计算（含该批输入 a0 与
  段内重算暂存，同一数组只计一次），逐批取高水位，再取各批最大值。

随机数约定（保证两种模式逐步一致）
----------------------------------
* 同一个 ``numpy.random.Generator`` 负责权重初始化与所有 dropout 掩码抽样；
* 掩码只在每批首次前向时按层顺序抽取一次，重算复用已生成的掩码、**不**再
  抽样，因此重算不会改变后续批次使用的随机序列。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .memory import MemoryTracker

NUM_HIDDEN_LAYERS = 4
NUM_WEIGHT_LAYERS = 5  # 4 个隐藏层 + 1 个输出层
LAST_HIDDEN = NUM_WEIGHT_LAYERS - 1  # 4


@dataclass
class TrainResult:
    losses: list[float]
    weights: list[dict]
    peak_bytes: int
    recompute_count: int
    layer_sizes: list[int]
    #: 每个批次各自的激活/掩码字节高水位；peak_bytes == max(peak_bytes_per_batch)
    peak_bytes_per_batch: list[int] = field(default_factory=list)


def _init_params(layer_sizes: list[int], rng: np.random.Generator):
    """He 正态初始化权重，偏置置零。"""
    params = []
    for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(loc=0.0, scale=np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
        b = np.zeros(fan_out, dtype=np.float64)
        params.append({"W": W, "b": b})
    return params


def _softmax_cross_entropy(logits: np.ndarray, y: np.ndarray):
    """返回 (平均交叉熵损失, dL/dlogits)。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    batch = logits.shape[0]
    loss = float(-np.log(probs[np.arange(batch), y]).mean())
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(batch), y] = 1.0
    dlogits = (probs - one_hot) / batch
    return loss, dlogits


def _draw_mask(rng: np.random.Generator, shape: tuple[int, int], keep_prob: float) -> np.ndarray:
    return rng.binomial(n=1, p=keep_prob, size=shape).astype(np.float64) / keep_prob


def train(
    batches: list[dict],
    seed: int,
    mode: str,
    keep_layers: Optional[list[int]],
    hidden_sizes: list[int],
    num_classes: Optional[int],
    keep_prob: float,
    learning_rate: float,
) -> TrainResult:
    if mode not in ("full", "checkpoint"):
        raise ValueError("mode 必须是 'full' 或 'checkpoint'")
    if len(hidden_sizes) != NUM_HIDDEN_LAYERS:
        raise ValueError(f"hidden_sizes 长度必须为 {NUM_HIDDEN_LAYERS}")
    if not 0.0 < keep_prob <= 1.0:
        raise ValueError("keep_prob 必须位于 (0, 1]")
    if not batches:
        raise ValueError("batches 不能为空")

    keep_set = set(keep_layers or [])
    invalid = [k for k in keep_set if not 1 <= k <= NUM_WEIGHT_LAYERS]
    if invalid:
        raise ValueError(f"keep_layers 层号必须在 1..{NUM_WEIGHT_LAYERS}，收到 {invalid}")

    first_x = np.asarray(batches[0]["x"], dtype=np.float64)
    if first_x.ndim != 2:
        raise ValueError("每个批次的 x 必须是二维数组")
    input_dim = first_x.shape[1]
    if num_classes is None:
        num_classes = int(max(int(np.asarray(b["y"]).max()) for b in batches)) + 1

    layer_sizes = [input_dim, *hidden_sizes, num_classes]
    rng = np.random.default_rng(seed)
    params = _init_params(layer_sizes, rng)
    tracker = MemoryTracker()
    recompute_count = 0
    losses: list[float] = []

    for batch in batches:
        X = np.asarray(batch["x"], dtype=np.float64)
        y = np.asarray(batch["y"], dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != input_dim:
            raise ValueError("批次 x 维度不一致或不是二维数组")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("批次 y 必须与 x 行数相同的一维标签数组")
        if y.min() < 0 or y.max() >= num_classes:
            raise ValueError(f"标签必须落在 [0, {num_classes - 1}]")

        # 掩码按层顺序一次性抽取，重算时复用，绝不重新抽样
        masks = []
        for l in range(1, NUM_WEIGHT_LAYERS):
            mask = _draw_mask(rng, (X.shape[0], layer_sizes[l]), keep_prob)
            masks.append(tracker.allocate(f"m{l}", mask))

        if mode == "full":
            loss, grads = _full_batch(X, y, params, masks, tracker)
        else:
            loss, grads, batch_recompute = _checkpoint_batch(
                X, y, params, masks, keep_set, tracker
            )
            recompute_count += batch_recompute

        losses.append(loss)
        for layer, grad in zip(params, grads):
            layer["W"] -= learning_rate * grad["W"]
            layer["b"] -= learning_rate * grad["b"]

        tracker.reset_batch()  # 批次末收口本批峰值并释放全部遗留条目

    return TrainResult(
        losses=losses,
        weights=[{"W": p["W"].tolist(), "b": p["b"].tolist()} for p in params],
        peak_bytes=tracker.peak_bytes,
        recompute_count=recompute_count,
        layer_sizes=layer_sizes,
        peak_bytes_per_batch=list(tracker.batch_peaks),
    )


# --------------------------------------------------------------------------- #
# 模式一：保留全部激活
# --------------------------------------------------------------------------- #
def _full_batch(X, y, params, masks, tracker: MemoryTracker):
    a_prev = tracker.allocate("a0", X)
    pre_activations: list[np.ndarray] = []
    activations: list[np.ndarray] = []

    for l in range(1, NUM_WEIGHT_LAYERS):
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(f"z{l}", np.empty((X.shape[0], W.shape[1]), dtype=np.float64))
        np.matmul(a_prev, W, out=z)
        z += b
        a = tracker.allocate(f"a{l}", np.empty_like(z))
        np.maximum(z, 0.0, out=a)
        a *= masks[l - 1]
        pre_activations.append(z)
        activations.append(a)
        a_prev = a

    # 输出层：logits 即 z5
    W5, b5 = params[-1]["W"], params[-1]["b"]
    logits = tracker.allocate(
        f"z{NUM_WEIGHT_LAYERS}",
        np.empty((X.shape[0], W5.shape[1]), dtype=np.float64),
    )
    np.matmul(a_prev, W5, out=logits)
    logits += b5

    loss, delta = _softmax_cross_entropy(logits, y)

    grads: list[dict] = [None] * NUM_WEIGHT_LAYERS
    # 输出层反传
    grads[-1] = {"W": a_prev.T @ delta, "b": delta.sum(axis=0)}
    grad_a_prev = delta @ W5.T

    # 隐藏层反传 l=4..1
    for l in range(NUM_WEIGHT_LAYERS - 1, 0, -1):
        z = pre_activations[l - 1]
        input_a = activations[l - 2] if l > 1 else tracker._alive["a0"]
        delta = grad_a_prev * masks[l - 1]
        delta = delta * (z > 0)
        grads[l - 1] = {"W": input_a.T @ delta, "b": delta.sum(axis=0)}
        if l > 1:
            grad_a_prev = delta @ params[l - 1]["W"].T

    return loss, grads


# --------------------------------------------------------------------------- #
# 模式二：只保留指定层输出，缺失激活按段重算
# --------------------------------------------------------------------------- #
class _SegmentScratch:
    """一个反传段的前向暂存句柄。

    ``z[l]`` / ``a[l]`` 里的数组分两类：

    * 段内未留存层重算得到的 ``rc_z{l}`` / ``rc_a{l}``：在 tracker 登记，
      反传逐层用后注销，段末 :meth:`close` 再兜底注销并清空字典引用；
    * 段端点（留存层）的 ``z{l}`` / ``a{l}``：直接引用前向长期保留的同一
      个数组，不分配、不复制，因此同一留存数组可跨多个段复用。
    """

    __slots__ = ("tracker", "z", "a", "recomputed")

    def __init__(self, tracker: MemoryTracker) -> None:
        self.tracker = tracker
        self.z: dict[int, np.ndarray] = {}
        self.a: dict[int, np.ndarray] = {}
        #: 本段真正执行过重算的层号（其 rc_* 数组归本段释放）
        self.recomputed: list[int] = []

    def close(self) -> None:
        """段末释放本段全部重算暂存并丢弃对数组的引用。

        调用后本段 rc_* 数组若无其他引用即被回收；留存端点数组不受影响
        （它们仍由 tracker 的 ``_alive`` 长期持有）。
        """
        for l in self.recomputed:
            self.tracker.free(f"rc_z{l}")
            self.tracker.free(f"rc_a{l}")
        self.z.clear()
        self.a.clear()
        self.recomputed.clear()


def _checkpoint_forward(X, y, params, masks, keep_set: set[int],
                        tracker: MemoryTracker):
    """checkpoint 模式的首次前向：只长期保留 a0 与 keep_set 指定层状态。

    返回 ``(loss, delta5)`` 元组：仅当输出层 5 被留存时（此时 logits 以
    ``a5`` 长期登记）在本函数内算好损失与 dL/dlogits；输出层未留存时返回
    ``None``，损失留到反传顶段重算层 5 时得到。

    所有前向临时数组都是本函数的局部变量，函数返回帧销毁后即释放，
    不会把未留存激活带到反传阶段。
    """
    batch = X.shape[0]
    # 输入 a0 始终留存（X 即本批 float64 输入数组，只登记这一次）
    a_prev = tracker.allocate("a0", X)

    for l in range(1, NUM_WEIGHT_LAYERS):
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(
            f"z{l}", np.empty((batch, W.shape[1]), dtype=np.float64)
        )
        np.matmul(a_prev, W, out=z)
        z += b
        a = tracker.allocate(f"a{l}", np.empty_like(z))
        np.maximum(z, 0.0, out=a)
        a *= masks[l - 1]

        if l not in keep_set:
            # 未留存的预激活 z_l：a_l 已算出，z_l 用完即释放（反传时重算）
            tracker.free(f"z{l}")
        if l - 1 >= 1 and (l - 1) not in keep_set:
            # a_{l-1} 已被第 l 层的 matmul 消费，且其本身未被要求留存
            tracker.free(f"a{l - 1}")
        a_prev = a

    W5, b5 = params[-1]["W"], params[-1]["b"]

    if NUM_WEIGHT_LAYERS in keep_set:
        # 输出层的激活就是 logits：z5 与 a5 是同一数组，直接以 a5 登记一次
        logits = tracker.allocate(
            "a5", np.empty((batch, W5.shape[1]), dtype=np.float64)
        )
        np.matmul(a_prev, W5, out=logits)
        logits += b5
        loss, delta5 = _softmax_cross_entropy(logits, y)
        if LAST_HIDDEN not in keep_set:
            tracker.free(f"a{LAST_HIDDEN}")  # a4 已用于层 5 matmul
        return loss, delta5

    # 输出层未留存：首次前向仍执行层 5，logits 作为前向暂存用后即释；
    # 反传顶段会从最近留存层重算层 5 并计算损失。
    z5 = tracker.allocate(
        "z5", np.empty((batch, W5.shape[1]), dtype=np.float64)
    )
    np.matmul(a_prev, W5, out=z5)
    z5 += b5
    tracker.free("z5")
    if LAST_HIDDEN not in keep_set:
        tracker.free(f"a{LAST_HIDDEN}")
    return None


def _recompute_segment(X, start, top, params, masks, tracker: MemoryTracker,
                       scratch: _SegmentScratch) -> int:
    """从留存层 ``a_start`` 重算 ``start+1..top`` 中的未留存层。

    ``start`` 与 ``top`` 中的留存层直接引用 tracker 长期数组（同一对象）；
    段内未留存层各执行一次前向，临时 ``rc_z{l}`` / ``rc_a{l}`` 登记到
    ``scratch``。返回本段重算层数。
    """
    batch = X.shape[0]
    scratch.a[start] = tracker._alive[f"a{start}"]
    if start > 0:
        scratch.z[start] = tracker._alive[f"z{start}"]
    a_cur = scratch.a[start]

    count = 0
    for l in range(start + 1, top + 1):
        if f"a{l}" in tracker._alive:
            # 留存层：直接复用长期留存的 a_l / z_l 同一数组，不执行、不分配
            scratch.a[l] = tracker._alive[f"a{l}"]
            scratch.z[l] = tracker._alive[f"z{l}"]
            a_cur = scratch.a[l]
            continue

        count += 1
        scratch.recomputed.append(l)
        W, b = params[l - 1]["W"], params[l - 1]["b"]
        z = tracker.allocate(
            f"rc_z{l}", np.empty((batch, W.shape[1]), dtype=np.float64)
        )
        np.matmul(a_cur, W, out=z)
        z += b
        scratch.z[l] = z

        a = tracker.allocate(f"rc_a{l}", np.empty_like(z))
        np.maximum(z, 0.0, out=a)
        a *= masks[l - 1]
        scratch.a[l] = a
        a_cur = a

    return count


def _output_stage(X, y, params, a4_input, output_kept: bool,
                   kept_loss_delta, tracker: MemoryTracker):
    """顶段的输出层（层 5）处理。

    * 输出层留存：``a5``(=logits) 是 tracker 中的长期数组，直接复用前向已算
      好的 ``(loss, delta5)``；
    * 输出层未留存：在 ``rc_z5`` 暂存中重算一次 logits，计算 loss 与
      ``delta5``，随后立即注销该暂存（本函数帧返回后局部引用一并消失）。

    返回 ``(loss, delta5, grad_W5, grad_b5, dL/da4, 重算增量)``。
    """
    batch = X.shape[0]
    W5, b5 = params[-1]["W"], params[-1]["b"]

    if output_kept:
        loss, delta5 = kept_loss_delta
    else:
        z5 = tracker.allocate(
            "rc_z5", np.empty((batch, W5.shape[1]), dtype=np.float64)
        )
        np.matmul(a4_input, W5, out=z5)
        z5 += b5
        loss, delta5 = _softmax_cross_entropy(z5, y)
        tracker.free("rc_z5")  # 用后即释；z5 仅由本帧局部变量引用

    grad_w5 = a4_input.T @ delta5
    grad_b5 = delta5.sum(axis=0)
    grad_a4 = delta5 @ W5.T
    return loss, delta5, grad_w5, grad_b5, grad_a4, (0 if output_kept else 1)


def _backward_segment(top, start, scratch: _SegmentScratch, masks, params,
                      carried_grad_a: Optional[np.ndarray],
                      tracker: MemoryTracker):
    """段内自顶向下反传 ``top..start+1``，返回 dL/da_start 与各层梯度。

    反传逐层使用 ``scratch`` 中的 z/a（重算暂存或留存层同一数组）；
    某重算层在本层梯度算完后立即注销其 ``rc_z{l}`` / ``rc_a{l}`` 条目。
    留存层的规范名 ``z{l}`` / ``a{l}`` 绝不在此释放。
    """
    grad_a = carried_grad_a
    seg_grads: dict[int, dict] = {}
    for l in range(top, start, -1):
        delta = grad_a * masks[l - 1]
        delta = delta * (scratch.z[l] > 0)
        seg_grads[l - 1] = {
            "W": scratch.a[l - 1].T @ delta,
            "b": delta.sum(axis=0),
        }
        grad_a = delta @ params[l - 1]["W"].T
        if l in scratch.recomputed:
            tracker.free(f"rc_z{l}")
            tracker.free(f"rc_a{l}")
    return grad_a, seg_grads


def _checkpoint_batch(X, y, params, masks, keep_set: set[int],
                      tracker: MemoryTracker):
    """前向只留存指定层输出（含其预激活 z，供反传直接使用）；反传按段重算。

    返回 ``(loss, grads, 本批重算次数)``。

    留存与重算语义
    --------------
    * 输入 a0 始终留存；keep_layers 中的层长期保留输出 a_l 与预激活 z_l
      （输出层 5 的留存物为 a5=logits，z5/a5 同一数组），留存层自身不重算。
    * 反传段边界为 ``{0, 留存隐藏层, 4}`` 去重排序，自顶向下逐段处理；
      段 (start, top] 两端中 start 为留存层，段内未留存层从 a_start 重算。
    * 每段结束调用 ``_SegmentScratch.close`` 释放本段全部暂存；留存数组
      跨段复用同一对象。
    * 重算次数按「每执行一层计一次」：每个未留存层每批恰好重算一次，
      故每批重算次数 = 权重层数 5 − 留存层数；重算复用已抽取的掩码，
      不抽新随机数。
    """
    kept_loss_delta = _checkpoint_forward(
        X, y, params, masks, keep_set, tracker
    )

    # 段边界：0、keep 中的隐藏层（1..4）、以及始终作为顶段边界的第 4 层
    boundaries = sorted({0, *(k for k in keep_set if 1 <= k <= LAST_HIDDEN),
                         LAST_HIDDEN})
    grads: list[Optional[dict]] = [None] * NUM_WEIGHT_LAYERS
    recompute_count = 0
    loss: Optional[float] = None
    carried: Optional[np.ndarray] = None  # dL / da_top，由顶层输出段给出

    for seg_idx in range(len(boundaries) - 1, 0, -1):
        start = boundaries[seg_idx - 1]  # 留存层（a_start 长期保留）
        top = boundaries[seg_idx]        # 段顶层号（<= 4；可能本身未留存）

        scratch = _SegmentScratch(tracker)
        # 重算段内未留存层 start+1 .. top（留存端点走长期引用，不计重算）
        recompute_count += _recompute_segment(
            X, start, top, params, masks, tracker, scratch
        )

        if top == LAST_HIDDEN:
            # 最顶段负责输出层 5：留存则复用 a5 与前向 loss/delta；
            # 未留存则在 rc_z5 暂存中重算并当场释放。
            loss, _delta5, grad_w5, grad_b5, carried, output_rc = _output_stage(
                X, y, params, scratch.a[LAST_HIDDEN],
                output_kept=(NUM_WEIGHT_LAYERS in keep_set),
                kept_loss_delta=kept_loss_delta,
                tracker=tracker,
            )
            grads[NUM_WEIGHT_LAYERS - 1] = {"W": grad_w5, "b": grad_b5}
            recompute_count += output_rc

        carried, seg_grads = _backward_segment(
            top, start, scratch, masks, params, carried, tracker
        )
        for idx, grad in seg_grads.items():
            grads[idx] = grad

        # 段末：释放本段全部重算暂存（注销条目 + 清空引用），
        # 确保进入下一段时上一段暂存不占内存、不被重复计入。
        scratch.close()

    assert loss is not None
    assert all(g is not None for g in grads)
    return loss, grads, recompute_count
