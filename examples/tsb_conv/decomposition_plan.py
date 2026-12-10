"""M5 问题分解规划 `decomposition_plan`（v3 §3 M5，ReWOO 三段，短路版）。

定位：复合问题的拆解规划（推理层）。差异性检验：分解规划是慢思考，talker
时延约束做不了。P1 排期提前实现（用户指定），**只供弹不接线**（v3 §1.5）。

- **In**：对 compound 问题生成子问题 DAG、模块内求解（检索/查表/推理）、
  聚合出子结论与未覆盖声明。
- **Out**：不做 query 理解（M4 的活——避免双解构口径漂移）；不做单原子查询的
  当轮补救（CDBR 边界）；user 节点不当轮硬等（进追问队列，候选给
  next_step/澄清策略——P0 不接线）。

**触发时机**：每轮醒 + run 内短路——读 M4 快照：`demands` ≤1 且 `ambiguity`
为空 → 立即返回（成本≈一次内存读）。事件版（M4 广播 compound）作后续优化。
本任务在回答完成后醒来（every_n_turns=1），产出的是当轮 query_plan 弹药；
接线（生成注入子结论）随 talker 改造，届时触发时机一并由接线方重排。

**输入**：M4（demands/answer_shape/constraints，**快照**）、facts、检索器。
消费决策（v3 §1.5-4）：**从容消费** M4——M5 是后台任务，demands 是它的存在
原料；**复用而非自算**（再解构一遍 query = 重复 M4 的慢思考，贵且两处口径会
漂移）；M4 当轮缺失/未就绪（at_turn ≠ 当轮）→ 该轮降级不跑（fail-open 回退
单查询语义）。

**输出**：`persistent["query_plan"]`——ReWOO 三段产物：
- **Plan**：LLM 生成子问题 DAG（节点 ≤5、深度 ≤2，超限降级直接单查询），
  每节点标 `answerable_by ∈ {docs, facts, user, infer}`；
- **Solve**：docs 节点模块内并行检索（与 semantic_cache 预测任务同权使用
  retriever）；facts 节点查表（F11-3：已确认事实键值清单进 Plan prompt，
  facts 节点由 LLM 引用 fact_key、程序精确查表，子问题子串带数字边界兜底）；
  user 节点进追问队列（user_pending）；infer 节点查既有 `inferred` 高置信
  判定卡（M6 重档 P1 未落地，未命中标 blocked；conclusion↔question 双自由
  文本匹配（子串/LCS≥4）的漏配与误配口径需在 M6 接线前复核——F11-4）；
- **Aggregate**：一次 LLM 合成中间结论（带子答案引用），缺失节点标 blocked、
  结论显式声明未覆盖部分（不假装完备）。

机制与失败模式：DAG 规模闸门（防分解失控）；子答案必须带引用（evidence
过关闸——solved 节点 evidence 为空即降 blocked）；聚合显式声明未覆盖；
任何节点失败不拖垮整计划（blocked 标记，其余照常聚合）。
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from kare.scheduler.models import CostClass, Level
from kare.scheduler.priority import priority
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import on

from examples.tsb_conv.query_understanding import UNDERSTANDING_KEY
from examples.tsb_conv.utils import contains_with_num_boundary, extract_json, load_prompt

logger = logging.getLogger(__name__)

# 弹药键（persistent）
QUERY_PLAN_KEY = "query_plan"

# DAG 闸门（v3 §3 M5：节点 ≤5、深度 ≤2）
MAX_NODES = 5
MAX_DEPTH = 2
# docs 节点检索批量
DOCS_TOP_K = 3
# infer 节点消费既有判定卡的门槛（与 talker 注入门槛一致）
INFER_CONFIDENCE = 0.7
INFER_FRESH_TURNS = 3

_ANSWERABLE_BY = frozenset({"docs", "facts", "user", "infer"})


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串长度（短串上的确定性匹配，O(len(a)*len(b))）。"""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def coerce_nodes(data: Any) -> Optional[list]:
    """把 LLM Plan JSON 规整为节点列表；结构性非法 → None（整计划作废）。

    - id 缺失顺序补齐（n1..nN）；question 必填（空即丢弃）；
    - answerable_by 非法 → docs（保守）；
    - fact_key 仅作 facts 节点的引用字段保留（F11-3，存在性由 lookup_facts
      对照已确认事实校验——引用不存在的 key = 查表 miss，回退子串兜底）；
    - depends_on 只保留对存在节点的引用。
    """
    if not isinstance(data, dict):
        return None
    raw = data.get("nodes")
    if not isinstance(raw, list) or not raw:
        return None
    nodes = []
    for n in raw:
        if not isinstance(n, dict):
            continue
        q = str(n.get("question") or "").strip()
        if not q:
            continue
        ab = str(n.get("answerable_by") or "").strip()
        if ab not in _ANSWERABLE_BY:
            ab = "docs"
        nodes.append({
            "id": str(n.get("id") or "").strip() or f"n{len(nodes) + 1}",
            "question": q[:200],
            "answerable_by": ab,
            "fact_key": str(n.get("fact_key") or "").strip()[:40],
            "depends_on": [str(d) for d in (n.get("depends_on") or []) if str(d).strip()],
        })
    if not nodes:
        return None
    # id 去重（冲突重命名）+ depends_on 引用校验
    seen = set()
    for i, n in enumerate(nodes):
        if n["id"] in seen:
            n["id"] = f"n{i + 1}"
            while n["id"] in seen:
                n["id"] = n["id"] + "x"
        seen.add(n["id"])
    valid_ids = {n["id"] for n in nodes}
    for n in nodes:
        n["depends_on"] = [d for d in n["depends_on"] if d in valid_ids and d != n["id"]]
    return nodes


def dag_depth(nodes: list) -> Optional[int]:
    """DAG 最长链深度（单节点=1）；有环 → None（非法，降级单查询）。"""
    by_id = {n["id"]: n for n in nodes}
    memo: dict = {}

    def _depth(nid: str, visiting: set) -> Optional[int]:
        if nid in memo:
            return memo[nid]
        if nid in visiting:
            return None   # 环
        visiting.add(nid)
        best = 1
        for dep in by_id[nid]["depends_on"]:
            d = _depth(dep, visiting)
            if d is None:
                return None
            best = max(best, d + 1)
        visiting.discard(nid)
        memo[nid] = best
        return best

    overall = 0
    for n in nodes:
        d = _depth(n["id"], set())
        if d is None:
            return None
        overall = max(overall, d)
    return overall


def _single_query_node(question: str) -> list:
    """闸门降级：直接单查询语义（单 docs 节点）。"""
    return [{"id": "n1", "question": question[:200], "answerable_by": "docs",
             "depends_on": []}]


def lookup_facts(question: str, facts: list, fact_key: str = "") -> Optional[tuple]:
    """facts 节点查表（F11-3 两级）：

    1. **fact_key 引用精确查**（注册表模式，优先）：LLM 对照注入的已知事实
       清单引用 key，程序按 key 精确查表——不依赖子问题措辞；
    2. **兜底**：已确认事实 key 带数字边界地出现在子问题中（key="年齢" 在
       "何歳まで…" 中字面不出现 → 漏查为已知限制，靠第 1 级兜住）。
    命中 → (答案, evidence)。
    """
    confirmed = [f for f in facts or []
                 if isinstance(f, dict) and f.get("status") != "unconfirmed"]
    if fact_key:
        for f in confirmed:
            if str(f.get("key") or "") == fact_key:
                value = str(f.get("value") or "")
                return f"「{fact_key}」は「{value}」と確認済み", [fact_key]
    for f in confirmed:
        key = str(f.get("key") or "")
        if key and contains_with_num_boundary(key, question):
            value = str(f.get("value") or "")
            return f"「{key}」は「{value}」と確認済み", [key]
    return None


def lookup_inferred(question: str, inferred: list, turn: int,
                    min_conf: float = INFER_CONFIDENCE,
                    fresh_turns: int = INFER_FRESH_TURNS) -> Optional[tuple]:
    """infer 节点查既有判定卡：新鲜 + 高置信 + 结论与子问题相关（LCS ≥4）。"""
    for i in inferred or []:
        if not isinstance(i, dict):
            continue
        try:
            conf = float(i.get("confidence", 0) or 0)
        except (TypeError, ValueError):
            continue
        if conf < min_conf:
            continue
        if turn - int(i.get("created_at_turn", 0) or 0) > fresh_turns:
            continue
        conclusion = str(i.get("conclusion") or "")
        if not conclusion:
            continue
        if conclusion in question or question in conclusion or _lcs_len(conclusion, question) >= 4:
            return conclusion, [i.get("id") or "inferred"]
    return None


@on(every_n_turns=1)
@priority(base=1, cost_class=CostClass.HIGH)
class DecompositionPlanTask(ReasonerTask):
    """M5 短路版后台任务：每轮醒 → 读 M4 快照短路 → compound 才跑 ReWOO 三段。

    短路语义（成本≈一次内存读）：M4 未就绪 / 非复合（demands ≤1 且无
    ambiguity）→ 立即返回，不写弹药（沿用现状单查询语义）。
    """

    task_prefix = "decomposition_plan"

    def __init__(self, llm: Any, plan_prompt_file: str, aggregate_prompt_file: str,
                 retriever: Any = None, max_nodes: int = MAX_NODES,
                 max_depth: int = MAX_DEPTH):
        super().__init__()
        self._llm = llm
        self._plan_prompt = load_prompt(plan_prompt_file)
        self._agg_prompt = load_prompt(aggregate_prompt_file)
        self._retriever = retriever
        self._max_nodes = max(1, int(max_nodes))
        self._max_depth = max(1, int(max_depth))

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = ctx.memory
        turn = sctx.turn_index

        # ── 短路：读 M4 快照（从容消费，未就绪即降级不跑） ──
        qu = sctx.read(UNDERSTANDING_KEY) or {}
        if not isinstance(qu, dict) or qu.get("at_turn") != turn:
            return self._skip("qu_not_ready")
        demands = qu.get("demands") or []
        if len(demands) <= 1 and not qu.get("ambiguity"):
            return self._skip("not_compound")

        query = str(qu.get("self_contained_query") or "").strip()
        if not query:
            return self._skip("no_query")

        # ── Plan：LLM 生成子问题 DAG ──
        nodes, plan_tokens = await self._plan(sctx, qu, query)
        if nodes is None:
            return TaskResult(task_id=self.task_id, actual_tokens=plan_tokens,
                              level=Level.L0, outputs={"parse_ok": False})
        degraded = False
        if len(nodes) > self._max_nodes:
            nodes = _single_query_node(query)
            degraded = True
        else:
            depth = dag_depth(nodes)
            if depth is None or depth > self._max_depth:
                nodes = _single_query_node(query)
                degraded = True

        # ── Solve：docs 并行检索 / facts 查表 / user 追问队列 / infer 查卡 ──
        # （纯程序段，零 LLM——token 记账只含 Plan/Aggregate 两段）
        await self._solve(sctx, nodes, turn)

        # ── Aggregate：一次 LLM 合成 + 未覆盖声明 ──
        conclusion, uncovered, confidence, agg_failed, agg_tokens = \
            await self._aggregate(query, nodes)

        plan = {
            "at_turn": turn,
            "query": query[:300],
            "nodes": nodes,
            "conclusion": conclusion,
            "uncovered": uncovered,
            "confidence": confidence,
            "aggregate_failed": agg_failed,
        }
        sctx.write(QUERY_PLAN_KEY, plan)
        solved = sum(1 for n in nodes if n.get("status") == "solved")
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=plan_tokens + agg_tokens,
            level=Level.L0,
            outputs={
                "parse_ok": True, "compound": True, "degraded": degraded,
                "nodes": len(nodes), "solved": solved,
                "user_pending": sum(1 for n in nodes if n.get("status") == "user_pending"),
                "blocked": sum(1 for n in nodes if n.get("status") == "blocked"),
                "aggregate_failed": agg_failed,
            },
        )

    # ---- 内部步骤 ----

    def _skip(self, reason: str) -> TaskResult:
        """短路返回（成本≈一次内存读，不写弹药）。"""
        return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                          outputs={"skipped": reason})

    async def _plan(self, sctx, qu: dict, query: str) -> tuple:
        """Plan 段：LLM → 节点 DAG。失败返回 (None, tokens)。

        已确认事实键值清单进 prompt（F11-3 注册表模式）：facts 节点由 LLM
        引用清单里的 key（fact_key），程序侧 lookup_facts 按引用精确查——
        不再依赖"key 恰好出现在 LLM 生成的子问题文本里"的裸字面匹配。
        """
        confirmed_facts = [
            f for f in (sctx.read("facts", []) or [])
            if isinstance(f, dict) and f.get("status") != "unconfirmed"
            and f.get("key") and f.get("value")
        ]
        facts_view = (
            " / ".join(f"{f.get('key')}={f.get('value')}" for f in confirmed_facts)
            or "（なし）"
        )
        prompt = (
            self._plan_prompt
            .replace("{self_contained_query}", query)
            .replace("{demands}", json.dumps(qu.get("demands") or [], ensure_ascii=False))
            .replace("{constraints}", json.dumps(qu.get("constraints") or [], ensure_ascii=False))
            .replace("{known_facts}", facts_view)
        )
        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="decomposition_plan")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("DecompositionPlanTask plan failed: %s", e)
            return None, 0
        return coerce_nodes(extract_json(raw)), max(1, (len(prompt) + len(raw)) // 4)

    async def _solve(self, sctx, nodes: list, turn: int) -> None:
        """Solve 段：按节点类型求解（evidence 过关闸：solved 必须带引用）。"""
        facts = sctx.read("facts", []) or []
        inferred = sctx.read("inferred", []) or []

        # docs 节点：模块内并行检索（与 semantic_cache 预测任务同权使用 retriever）
        docs_nodes = [n for n in nodes if n["answerable_by"] == "docs"]
        results = []
        if docs_nodes and self._retriever is not None:
            gathered = await asyncio.gather(
                *(self._retriever.retrieve(n["question"], top_k=DOCS_TOP_K)
                  for n in docs_nodes),
                return_exceptions=True,
            )
            results = list(gathered)
        # F9-2：按节点 id 映射检索结果（list.index 按内容找位置，两个子问题
        # 文本相同会错位；coerce_nodes 已保证 id 唯一）
        docs_pos = {n["id"]: i for i, n in enumerate(docs_nodes)}
        for n in nodes:
            n.setdefault("status", "blocked")
            n["answer"], n["evidence"] = "", []
            if n["answerable_by"] == "docs":
                self._solve_docs(n, results[docs_pos[n["id"]]]
                                 if n["id"] in docs_pos else None)
            elif n["answerable_by"] == "facts":
                hit = lookup_facts(n["question"], facts,
                                   fact_key=n.get("fact_key") or "")
                if hit is not None:
                    n.update(status="solved", answer=hit[0], evidence=list(hit[1]))
                else:
                    n.update(status="blocked", blocked_reason="no_fact")
            elif n["answerable_by"] == "user":
                # user 节点：进追问队列（候选给 next_step/澄清策略，P0 不接线）
                n.update(status="user_pending", question=n["question"])
            elif n["answerable_by"] == "infer":
                hit = lookup_inferred(n["question"], inferred, turn)
                if hit is not None:
                    n.update(status="solved", answer=hit[0], evidence=list(hit[1]))
                else:
                    n.update(status="blocked", blocked_reason="infer_pending")
            # evidence 过关闸：solved 必须带引用
            if n.get("status") == "solved" and not n.get("evidence"):
                n.update(status="blocked", blocked_reason="no_evidence")

    def _solve_docs(self, node: dict, res: Any) -> None:
        """单个 docs 节点求解：对应检索结果 → answer（知识摘要）+ evidence（knowledge_id）。"""
        if self._retriever is None:
            node.update(status="blocked", blocked_reason="no_retriever")
            return
        if res is None or isinstance(res, Exception) or not res:
            node.update(status="blocked", blocked_reason="no_docs")
            return
        docs = [d for d in res if isinstance(d, dict)][:DOCS_TOP_K]
        kids = [d.get("knowledge_id") or d.get("id") for d in docs
                if d.get("knowledge_id") or d.get("id")]
        if not kids:
            node.update(status="blocked", blocked_reason="no_docs")
            return
        answer = " / ".join(
            str(d.get("summary") or d.get("question") or "")[:120] for d in docs)
        node.update(status="solved", answer=answer, evidence=kids)

    async def _aggregate(self, query: str, nodes: list) -> tuple:
        """Aggregate 段：一次 LLM 合成结论（带引用）+ 未覆盖声明。

        失败 → (None, 全部未解决子问题, 0, True, tokens)——计划仍写盘
        （子答案本身是弹药），aggregate_failed 标记。
        """
        solved = [n for n in nodes if n.get("status") == "solved"]
        all_uncovered = [n["question"] for n in nodes if n.get("status") != "solved"]
        if not solved:
            return None, [n["question"] for n in nodes], 0.0, True, 0
        node_view = [
            {"id": n["id"], "question": n["question"], "answerable_by": n["answerable_by"],
             "status": n.get("status"), "answer": (n.get("answer") or "")[:300],
             "evidence": n.get("evidence") or []}
            for n in nodes
        ]
        prompt = (
            self._agg_prompt
            .replace("{query}", query)
            .replace("{nodes}", json.dumps(node_view, ensure_ascii=False))
        )
        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="decomposition_aggregate")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("DecompositionPlanTask aggregate failed: %s", e)
            return None, all_uncovered, 0.0, True, 0
        data = extract_json(raw)
        if not isinstance(data, dict) or not str(data.get("conclusion") or "").strip():
            return None, all_uncovered, 0.0, True, max(1, (len(prompt) + len(raw)) // 4)
        try:
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.5) or 0.5)))
        except (TypeError, ValueError):
            conf = 0.5
        uncovered = [str(u) for u in (data.get("uncovered") or []) if str(u).strip()]
        return (str(data["conclusion"]).strip(), uncovered, conf, False,
                max(1, (len(prompt) + len(raw)) // 4))