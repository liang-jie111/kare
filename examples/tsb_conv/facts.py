"""Facts 状态逻辑：已确认事实与待确认信息同表维护（前台 talker 当轮生效）。

设计（docs/pending_设计分析.md 第 6 节，职能内聚）：
- facts 是唯一的**信息表**：用户信息要么已确认（status=confirmed），要么待确认
  （status=unconfirmed，附 why_needed / precedence）——不设独立 pending 状态。
- 判定（LLM 增删改意图）与落地（确定性 apply）解耦：LLM 输出 `facts` + `pending`
  两段操作，`apply_fact_ops` 一次落地到同一持久键 `facts`。
- `FactsUpdater`：拼 prompt → LLM → 确定性 apply，可被 talker 前台同步调用。

核心：
- `apply_fact_ops(facts, ops, turn, pending_ops)`：事实 + 待确认 确定性执行
- `seed_default_facts(facts, defaults, turn)`：首轮进线预置默认假设（default 标记）
- `has_condition_fact(facts)`：表里是否有条件维度事实（生成侧据此强制采信 facts）
- `FactsUpdater`：负责人（持有 llm + prompt），`async update(sctx, user_input)` 当轮更新
"""

from __future__ import annotations

from typing import Any, Optional

from examples.tsb_conv.utils import coerce_state_ops, extract_json, format_history, state_json

# 首轮进线的「默认已确认事实」：**当前为空——不预置任何默认事实**。
#
# 曾经默认 `国籍=日本` / `年齢=満18歳以上` / `手続き窓口=WEB`。它们会被下游当成
# 「用户已确认事实」去断言/开火（生成侧 `facts_block` 块标题就是「断言可」，
# 判官侧 `_format_facts` → `{confirmed_facts}` 也照收），factsgate 全量跑里造出
# q69/77/120/121（国籍污染生成）、q99（年齢污染）、q28（判官拿默认国籍误报）等翻转。
#
# 2026-10-14 先收窄到只留 `手続き窓口=WEB`，q28 证明**留下的那条照样能当假前提**：
# 题面本身问的就是渠道（郵送の住所変更），claim 核验却拿「用户已确认手续窗口为 WEB」
# 给「郵送不适用于你」背书；同日消融（`default_facts=[]`）同题一次跑出正确答案。
# **默认事实安不安全取决于话题，不取决于 key**，故全部取消。
#
# 机制保留：`reasoner.default_facts` 在 config 里配了非空列表仍会预置
# （见 `FactsUpdater._seed_defaults`）——要重新启用某条默认，配 config 即可。
DEFAULT_FACTS: list = []

# 「条件维度」键：取这些事实的**值**会改写答案的分支——知识库里大量条目是
# 「インターネットでお申し込みの場合」「満80歳以上の方は…」这类**条件特定**条，
# 值的不同决定套哪一条。故只要表里有其中之一，生成侧就必须看得到事实，
# 否则会拿通用条覆盖条件条（标本 q152：手続き窓口=WEB 没进弹药 → 照抄了
# 无条件的「インターネットバンキングのご登録に必要な暗証番号」）。
# 口径与 `prompts/reasoner/facts_state.md` 的「待确认事项固定口径清单」一致。
CONDITION_KEYS: tuple = (
    "国籍", "年齢", "手続き窓口", "口座種別", "本人確認書類",
    "在留資格", "印鑑", "スマートフォン所有", "住所確認",
)


def has_condition_fact(facts: list) -> bool:
    """表里是否有「已确认且取值非空」的条件维度事实（见 `CONDITION_KEYS`）。

    只看已确认（status 缺省视为 confirmed）且 value 非空——待确认条目 value 为空，
    呈现出来只会是 `{"key":"印鑑","value":""}` 这种噪音，不构成"能改写分支的取值"。
    """
    for f in facts or []:
        if not isinstance(f, dict):
            continue
        key = str(f.get("key") or "").strip()
        if key not in CONDITION_KEYS:
            continue
        if str(f.get("value") or "").strip() and f.get("status", "confirmed") == "confirmed":
            return True
    return False


def seed_default_facts(facts: list, defaults: list, turn: int) -> list:
    """首轮进线时预置默认已确认事实（带 `default` 标记，可被用户推翻）。

    - 不是用户所说：条目带 `"default": True`，供 facts_state 提示词与下游识别。
    - 同 key 已存在（无论 confirmed / unconfirmed）→ 跳过，不覆盖已有信息
      （幂等、可重入；默认值不压用户已给出的值）。
    """
    out = [dict(f) for f in facts or []]
    seen = {f.get("id") or f.get("key") for f in out}
    for d in defaults or []:
        key = str(d.get("key") or "").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append({
            "id": key, "key": key, "value": d.get("value", ""),
            "source_quote": "", "status": "confirmed",
            "confirmed_at_turn": turn, "default": True,
        })
    return out


def apply_fact_ops(facts: list, ops: dict, turn: int,
                   pending_ops: Optional[dict] = None) -> list:
    """确定性执行 facts（已确认）+ pending（待确认）两段操作。

    id 即 key（稳定身份）。语义：
    - facts.add：同 key 已存在且为 unconfirmed 且新条目带 value → **转正**
      （status=confirmed，confirmed_at_turn=turn）；已存在且 confirmed → 幂等跳过
      （防覆盖，纠正走 update）；否则新增 confirmed 条目。
    - pending.add：写入 status=unconfirmed 条目（value 为空，附 why_needed/precedence）；
      同 key 已存在（无论状态）→ 幂等跳过。
    - pending.update：仅对 unconfirmed 条目改 why_needed / precedence。
    - pending.delete：仅移除 unconfirmed 条目（不误删已确认事实）。
    """
    by_id = {f["id"]: dict(f) for f in facts}
    for a in ops.get("add", []):
        key = a.get("key") or ""
        if not key:
            continue
        existing = by_id.get(key)
        if existing is not None:
            # 同 key 已存在：待确认 + 本轮带值 → 转正；已确认 → 幂等跳过
            if existing.get("status") == "unconfirmed" and a.get("value"):
                promoted = dict(existing)
                promoted.update({
                    "value": a.get("value", ""),
                    "source_quote": a.get("source_quote", ""),
                    "status": "confirmed", "confirmed_at_turn": turn,
                })
                # 待确认专属字段随转正移除
                for k in ("opened_at_turn", "why_needed", "precedence"):
                    promoted.pop(k, None)
                by_id[key] = promoted
            continue
        by_id[key] = {
            "id": key, "key": key, "value": a.get("value", ""),
            "source_quote": a.get("source_quote", ""),
            "status": "confirmed", "confirmed_at_turn": turn,
        }
    for u in ops.get("update", []):
        uid = u.get("id") or ""
        if uid not in by_id:
            continue  # 无效 id 忽略
        f = dict(by_id[uid])
        f["value"] = u.get("value", f["value"])
        f["source_quote"] = u.get("source_quote", f.get("source_quote", ""))
        f["updated_at_turn"] = turn
        if u.get("value"):
            f.pop("default", None)  # 用户给出真值 → 不再是「进线默认假设」
        by_id[uid] = f
    for did in ops.get("delete", []):
        by_id.pop(did, None)

    # pending（待确认）段：只落 status=unconfirmed 条目，不碰已确认事实
    pops = pending_ops or {}
    for a in pops.get("add", []):
        key = a.get("key") or ""
        if not key or key in by_id:
            continue  # 已存在（含已确认）→ 幂等；待确认改口径走 update
        by_id[key] = {
            "id": key, "key": key, "value": "",
            "status": "unconfirmed",
            "why_needed": a.get("why_needed", ""),
            "precedence": a.get("precedence", 0),
            "opened_at_turn": turn,
        }
    for u in pops.get("update", []):
        uid = u.get("id") or ""
        f = by_id.get(uid)
        if f is None or f.get("status") != "unconfirmed":
            continue  # 只对待确认条目生效
        f = dict(f)
        if "why_needed" in u:
            f["why_needed"] = u["why_needed"]
        if "precedence" in u:
            f["precedence"] = u["precedence"]
        by_id[uid] = f
    for did in pops.get("delete", []):
        f = by_id.get(did)
        if f is not None and f.get("status") == "unconfirmed":
            by_id.pop(did, None)

    # 已确认保持原顺序；待确认按 precedence 降序排在后
    confirmed = [f for f in by_id.values() if f.get("status") != "unconfirmed"]
    unconfirmed = sorted(
        (f for f in by_id.values() if f.get("status") == "unconfirmed"),
        key=lambda f: -f.get("precedence", 0),
    )
    return confirmed + unconfirmed


def build_facts_prompt(
    template: str,
    *,
    facts: list,
    history_dialog: str,
    user_input: str,
) -> str:
    """拼 facts 更新 prompt（{current_facts} 注入全量表：已确认 + 待确认）。"""
    return (
        template
        .replace("{current_facts}", state_json(facts, "facts"))
        .replace("{history_dialog}", history_dialog)
        .replace("{user_input}", user_input)
    )


class FactsUpdater:
    """facts 更新器：拼 prompt → LLM 判定 → 确定性 apply（已确认与待确认同表）。

    - 前台（talker）：`async update(sctx, user_input)` → 当轮生效，只写 facts
    - fail-open：LLM 异常 / 解析失败 → 不动 facts，返回 False
    """

    def __init__(self, llm: Any, prompt: str, *, task_tag: str = "facts_state",
                 default_facts: Optional[list] = None):
        self._llm = llm
        self._prompt = prompt
        self._task_tag = task_tag
        # 首轮进线预置的默认已确认事实（空/None = 不预置，纯按用户所说维护）
        self._default_facts = list(default_facts or [])

    def _seed_defaults(self, sctx, turn: int) -> None:
        """首轮进线预置默认已确认事实（仅当注入 default_facts 且为首轮时生效）。"""
        if not self._default_facts or turn > 1:
            return
        cur = list(sctx.read("facts", []) or [])
        seeded = seed_default_facts(cur, self._default_facts, turn)
        if len(seeded) > len(cur):
            sctx.write("facts", seeded)

    def build_prompt(self, sctx, user_input: str) -> str:
        return build_facts_prompt(
            self._prompt,
            facts=sctx.read("facts", []),
            history_dialog=format_history(tuple(sctx.history)),
            user_input=user_input,
        )

    async def update(self, sctx, user_input: str) -> tuple[bool, int]:
        """更新 ctx.persistent['facts']（当轮生效）。返回 (是否成功, 估算 tokens)。"""
        turn = sctx.turn_index
        self._seed_defaults(sctx, turn)   # 首轮进线：先落默认假设，再让 LLM 在其上增量更新
        prompt = self.build_prompt(sctx, user_input)
        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag=self._task_tag)
            ops = coerce_state_ops(turn, extract_json(raw))
        except Exception:  # noqa: BLE001 - fail-open
            return False, 0

        fact_ops = ops.get("facts") or {}
        pending_ops = ops.get("pending") or {}
        sctx.write("facts", apply_fact_ops(
            sctx.read("facts", []), fact_ops, turn, pending_ops=pending_ops))
        tokens = max(1, int((len(prompt) + len(raw or "")) / 4))
        return True, tokens