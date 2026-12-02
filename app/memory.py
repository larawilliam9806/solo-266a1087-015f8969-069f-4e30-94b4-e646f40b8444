"""激活与 dropout 掩码的字节峰值跟踪器（仅统计这两类张量）。

口径（与训练引擎的段生命周期严格一致）
--------------------------------------
* 用「命名条目」显式记录当前仍然存活的激活 / 掩码数组，每个名字一条，
  并以 ``id(arr)`` 去重：同一数组无论以几个名字被引用都只计一次，
  重复登记 / 重复释放都会被防御性检查拦住。
* 每次分配 / 释放后刷新当前总字节，并维护两个高水位：
  - ``peak_bytes``：整个训练过程（跨所有批次）的最大值，不回落；
  - ``batch_peaks``：每个批次内「实际同时存活字节」的最大值，
    由 :meth:`reset_batch` 在批次结束时收口。
  因而 ``peak_bytes == max(batch_peaks)``，即题目要求的
  「单批内实际同时存活 …… 取各批最大值」。
* 跟踪器持有存活数组的强引用，保证在 :meth:`free` 之前数组不会被回收；
  引擎在段末 / 用后显式 ``free`` 并丢弃临时字典引用后，数组立即释放，
  跟踪器账本与进程内真实存活集合保持一致。
* 重算产生的临时激活在同一段内分配、段末释放，其峰值自然计入；
  权重、偏置、梯度、优化器状态以及 softmax 内部临时量不在统计范围内。
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


class MemoryTracker:
    """跟踪激活与 dropout 掩码合计占用的字节峰值。"""

    def __init__(self) -> None:
        # name -> ndarray，持有引用，保证数组在 free 之前不会被回收
        self._alive: Dict[str, np.ndarray] = {}
        # id(arr) -> 登记名，用于同一数组去重与重复登记拦截
        self._ids: Dict[int, str] = {}
        self.current_bytes: int = 0
        self.peak_bytes: int = 0
        #: 每个批次内的字节高水位（reset_batch 时追加）
        self.batch_peaks: List[int] = []
        self._batch_peak: int = 0

    def _note(self) -> None:
        """刷新批次内与全流程高水位（字节只可能在分配后创新高）。"""
        if self.current_bytes > self._batch_peak:
            self._batch_peak = self.current_bytes
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def allocate(self, name: str, arr: np.ndarray) -> np.ndarray:
        """登记一个存活的激活 / 掩码数组；同一数组只允许登记一次。"""
        if name in self._alive:
            raise KeyError(f"activation name already allocated: {name}")
        arr_id = id(arr)
        if arr_id in self._ids:
            raise KeyError(
                f"array already registered under name: {self._ids[arr_id]}"
            )
        self._alive[name] = arr
        self._ids[arr_id] = name
        self.current_bytes += int(arr.nbytes)
        self._note()
        return arr

    def free(self, name: str) -> None:
        """释放一个已登记的激活 / 掩码数组；名字不存在时为幂等 no-op。"""
        arr = self._alive.pop(name, None)
        if arr is None:
            return
        self._ids.pop(id(arr), None)
        self.current_bytes -= int(arr.nbytes)
        if self.current_bytes < 0:  # 防御性检查
            self.current_bytes = 0

    def alive_names(self) -> list[str]:
        return sorted(self._alive)

    def alive_bytes(self) -> int:
        """当前登记存活数组的合计字节（即 current_bytes）。"""
        return self.current_bytes

    def reset_batch(self) -> None:
        """批次结束：收口本批高水位并释放可能遗留的全部条目。"""
        self.batch_peaks.append(self._batch_peak)
        self._batch_peak = 0
        for name in list(self._alive):
            self.free(name)
        assert self.current_bytes == 0
        assert self.peak_bytes == max(self.batch_peaks)
