"""配额与记账：SessionQuota / GlobalBudget。

资源层的两个核心对象：
- 全局预算先拆主路预留（G_total → G_main + G_reason），主路不可被 Reasoner 挪用；
- 两步记账（准入预留预估 → 执行后真实 usage 校准）；
- 滚动窗口 + 自适应权重（α 反哺）。

记账模型：
- `try_reserve(est)` 准入时**预留**预估 token（防多 session 并发超卖）；
- `charge_actual(actual, est)` 任务完成后**释放预留、按真实值记账**；
- 超支记入 `overrun`，下一窗口经 α 反哺权重。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 预留给 D 组（同步任务）的配额比例
SYNC_RATIO: float = 0.2
# 超额反哺系数（α）：超支 session 下窗口的权重上调幅度
ALPHA: float = 0.5


@dataclass
class SessionQuota:
    """单个 session 的配额与记账。"""

    session_id: str = ""
    quota: int = 0              # q_i（每窗口重算）
    consumed: int = 0           # 当前窗口已消耗（真实值）
    reserved: int = 0           # 已预留未执行
    sync_budget: int = 0        # q_sync 预留（D 组专用）
    overrun: float = 0.0        # 超额率，供下一窗口 α 反哺
    weight: float = 1.0         # 自适应权重（active × priority × (1+α·overrun)）
    priority: float = 1.0       # session 优先级（付费/免费）
    active: float = 1.0         # 活跃度 0~1

    def __post_init__(self) -> None:
        self._sync_reserved: int = 0  # D 组预留池的已预留量

    # ---- 准入检查 ----
    def can(self, est: int) -> bool:
        """普通任务：预估 ≤ 剩余配额。"""
        return self.reserved + est <= self.quota

    def try_reserve(self, est: int) -> bool:
        if not self.can(est):
            return False
        self.reserved += est
        return True

    def refund(self, est: int) -> None:
        """执行失败/未跑时释放预留。"""
        self.reserved = max(0, self.reserved - est)

    def refund_sync(self, est: int) -> None:
        """D 组任务失败/未跑时释放 sync 预留。"""
        self.sync_reserved = max(0, self.sync_reserved - est)

    def can_sync(self, est: int) -> bool:
        """D 组专用：走 q_sync 预留池，不计入普通配额。"""
        return self.sync_reserved + est <= self.sync_budget

    def try_reserve_sync(self, est: int) -> bool:
        if not self.can_sync(est):
            return False
        self.sync_reserved += est
        return True

    # ---- 记账（真实校准）----
    def charge_actual(self, actual: int, est: int) -> None:
        """任务完成后：释放预留、按真实 usage 记账，超支记入 overrun。"""
        self.reserved = max(0, self.reserved - est)
        self._record_consumed(actual)

    def charge_actual_sync(self, actual: int, est: int) -> None:
        """D 组任务完成后：释放 sync 预留、按真实 usage 记账。"""
        self.sync_reserved = max(0, self.sync_reserved - est)
        self._record_consumed(actual)

    def charge_consumed(self, actual: int) -> None:
        """绕过预算（forced/抢占）时：只记账 consumed，不碰任何预留。"""
        self._record_consumed(actual)

    def _record_consumed(self, actual: int) -> None:
        """记账 consumed 并更新 overrun（不碰任何预留）。"""
        self.consumed += actual
        if self.consumed > self.quota:
            self.overrun = (self.consumed - self.quota) / max(1, self.quota)

    # ---- 窗口重算 ----
    def recompute(self, g_reason: int) -> None:
        """每窗口：按权重重算 q_i，重置记账与预留。"""
        self.quota = max(1, int(g_reason * self.weight))
        self.consumed = 0
        self.reserved = 0
        self.sync_reserved = 0
        self.sync_budget = max(1, int(self.quota * SYNC_RATIO))
        self.overrun = 0.0

    @property
    def sync_reserved(self) -> int:  # 预留字段（dataclass 不能直接声明带默认的可变，用属性兜底）
        return self._sync_reserved

    @sync_reserved.setter
    def sync_reserved(self, v: int) -> None:
        self._sync_reserved = v


@dataclass
class GlobalBudget:
    """跨 session 全局预算：G_total 拆主路预留后，Reasoner 只用 G_reason。"""

    g_total: int = 0        # 来自服务商 TPM 限流 × 财务，留 10-20% 余量
    g_main: int = 0         # 主路预留（Talker，不可被 Reasoner 挪用）
    g_reason: int = 0       # = g_total - g_main
    reserved: int = 0       # 各 session 已预留未执行总和
    used_actual: int = 0    # 实际已消耗（滚动窗口）
    rolling_used: list[int] = field(default_factory=list)  # 窗口内各任务真实消耗

    def __post_init__(self) -> None:
        self.g_reason = self.g_total - self.g_main

    def try_reserve(self, est: int) -> bool:
        """全局层面预留（防并发超卖）。"""
        if self.reserved + est <= self.g_reason:
            self.reserved += est
            return True
        return False

    def refund(self, est: int) -> None:
        self.reserved = max(0, self.reserved - est)

    def charge_actual(self, actual: int, est: int) -> None:
        self.reserved = max(0, self.reserved - est)
        self.used_actual += actual
        self.rolling_used.append(actual)

    def window_utilization(self) -> float:
        """窗口利用率（0~1），供扩缩容/告警。"""
        return min(1.0, self.used_actual / max(1, self.g_reason))

    def recompute_window(self) -> None:
        """每窗口清零滚动记账（权重重算在各 session.recompute 内做）。"""
        self.used_actual = 0
        self.rolling_used = []