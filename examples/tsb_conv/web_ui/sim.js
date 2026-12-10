/* KARE 对话模拟器前端逻辑：加载资源 → NDJSON 流式跑 episode → 渲染轮次 + 终局评估 */
"use strict";

const $ = (id) => document.getElementById(id);
let running = false;
let runningAll = false;

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// ── 当前模式（probe / journey）──
function currentSim() { return $("simulator").value; }

function isJourney() { return currentSim() === "journey"; }

// 模式切换：probe 显示画像/首问，journey 显示剧本
function applyMode() {
  const j = isJourney();
  $("persona_label").classList.toggle("hidden", j);
  $("seed_label").classList.toggle("hidden", j);
  $("seed_range_label").classList.toggle("hidden", j);
  $("chain_label").classList.toggle("hidden", !j);
  $("batch_title").textContent = j ? "批量跑全部剧本（导出 xlsx）" : "批量跑全部首问（导出 xlsx）";
  $("run_all").textContent = j ? "▶ 批量跑全部剧本并导出 xlsx" : "▶ 批量跑全部并导出 xlsx";
  loadResources();
}

// ── 加载 env 内置资源（probe=首问/画像，journey=剧本）到下拉框 ──
async function loadResources() {
  const base = $("env_base").value.trim();
  try {
    if (isJourney()) {
      const res = await fetch(`/api/sim/chains?env_base=${encodeURIComponent(base)}`).then((r) => r.json());
      $("chain").innerHTML = (res.chains || []).map((c) =>
        `<option value="${escapeHtml(c.chain_id)}">${escapeHtml(c.chain_id)} · ${escapeHtml(c.scenario || "")} · ${escapeHtml(c.journey_tag || "")}</option>`).join("");
      $("status").textContent = `已加载 ${(res.chains || []).length} 剧本`;
      return;
    }
    const [seeds, personas] = await Promise.all([
      fetch(`/api/sim/seeds?env_base=${encodeURIComponent(base)}`).then((r) => r.json()),
      fetch(`/api/sim/personas?env_base=${encodeURIComponent(base)}`).then((r) => r.json()),
    ]);
    $("persona").innerHTML = (personas.personas || []).map((p, i) => {
      // 取特征字段做简介（不取通用的是/否答字段，避免所有画像看起来一样）
      const focus = [
        ["口座開設種別", "開設"],
        ["個人開設種別", "種別"],
        ["在留資格", "在留"],
        ["日本国籍の有無", "国籍"],
        ["手続き窓口", "窓口"],
        ["年齢", "歳"],
      ];
      const brief = focus.map(([k, label]) => {
        const v = (p.fields || {})[k];
        return v && v !== "該当情報なし" ? `${label}=${v}` : null;
      }).filter(Boolean).slice(0, 3).join("，");
      return `<option value="${i}">${p.persona_id}${brief ? " · " + escapeHtml(brief) : ""}</option>`;
    }).join("");
    $("seed").innerHTML = (seeds.seeds || []).map((s) =>
      `<option value="${s.index}">[${s.index}] ${escapeHtml(s.question)}</option>`).join("");
    $("status").textContent =
      `已加载 ${(personas.personas || []).length} 画像 / ${(seeds.seeds || []).length} 首问`;
  } catch (e) {
    $("status").textContent = "加载资源失败（检查服务地址）: " + e;
  }
}

// ── 渲染单轮卡片（含可折叠 debug 快照）──
function turnCard(t) {
  const card = document.createElement("div");
  card.className = "turn";
  const g = (t.debug && t.debug.guard) || {};
  const tk = (t.debug && t.debug.talker) || {};
  const qClass = tk.quality_ok === true ? "ok" : tk.quality_ok === false ? "bad" : "";
  card.innerHTML = `
    <div class="t-head">
      Turn ${t.turn}
      <span class="tag route">${escapeHtml(tk.route || "-")}</span>
      <span class="tag guard">guard=${escapeHtml(g.action || "-")}(${escapeHtml(g.reason || "")})</span>
      <span class="tag q ${qClass}">q=${tk.quality_ok ?? "-"}</span>
      ${t.debug && t.debug.duration_ms != null ? `<span class="tag">${t.debug.duration_ms}ms</span>` : ""}
    </div>
    <div class="msg customer">👤 ${escapeHtml(t.customer)}</div>
    <div class="msg agent">🤖 ${escapeHtml(t.agent || "（空回复）")}</div>
    <details class="debug"><summary>debug</summary>
      <pre>${escapeHtml(JSON.stringify(t.debug, null, 2))}</pre>
    </details>`;
  return card;
}

// 取 eval 维度分：兼容平铺（journey 8 维在顶层）与 dimension_scores（probe 4 维）
function evalDims(ev) {
  const dims = ev.dimension_scores || {};
  if (Object.keys(dims).length) return dims;
  const skip = { final_score: 1, average_score: 1, score: 1, confidence: 1, summary: 1,
                 critical_issues: 1, issues: 1, problematic_turns: 1, dimensions_hit: 1,
                 dimension_comments: 1 };
  const out = {};
  for (const [k, v] of Object.entries(ev)) {
    if (typeof v === "number" && !k.endsWith("_comment") && !skip[k]) out[k] = v;
  }
  return out;
}

// ── 渲染终局评估（probe 4 维 score / journey 8 维 average_score，均兼容）──
function renderEval(ev) {
  const el = $("eval");
  el.classList.remove("hidden");
  const evalObj = ev.eval || {};
  const dims = evalDims(evalObj);
  const bars = Object.entries(dims).map(([k, v]) => `
    <div class="dim"><span>${escapeHtml(k)}</span>
      <div class="bar"><div class="fill ${v < 70 ? "warn" : ""}" style="width:${v}%"></div></div>
      <b>${v}</b></div>`).join("");
  // 新 API issues（{turn_id, dimension, detail}）；兼容 critical_issues / problematic_turns
  const rawProblems = evalObj.issues || evalObj.critical_issues || evalObj.problematic_turns || [];
  const problems = rawProblems.map((p) =>
    `<li>turn${p.turn_id} [${escapeHtml(p.dimension)}] ${escapeHtml(p.detail || p.reason || "")}</li>`).join("");
  const score = evalObj.final_score ?? evalObj.average_score ?? evalObj.score;
  const scoreTag = evalObj.final_score != null ? "final" : evalObj.average_score != null ? "avg" : "score";
  el.innerHTML = `
    <h2>终局评估</h2>
    <div class="score">${scoreTag} <b>${score ?? "-"}</b>/100 ·
      置信度 ${evalObj.confidence ?? "-"}</div>
    <div class="meta">persona=${escapeHtml(ev.persona || "-")} ·
      ${ev.terminated ? "自然终止" : ev.truncated ? "步数截断" : "-"} ·
      end_reason=${escapeHtml(ev.end_reason || "-")}</div>
    <div class="dims">${bars || "（无维度分）"}</div>
    <div class="problems"><h3>问题轮次</h3>${problems ? `<ul>${problems}</ul>` : `<p>（无问题）</p>`}</div>
    ${evalObj.summary ? `<div class="summary">💬 ${escapeHtml(evalObj.summary)}</div>` : ""}`;
}

// ── 开始一轮模拟：POST /api/sim/run_stream，逐行解析 NDJSON ──
async function run() {
  if (running) return;
  running = true;
  $("run").disabled = true;
  $("turns").innerHTML = "";
  $("eval").classList.add("hidden");
  const req = {
    env_base: $("env_base").value.trim(),
    simulator: currentSim(),
    persona_index: parseInt($("persona").value || "0", 10),
    max_turns: parseInt($("max_turns").value || "12", 10),
  };
  if (isJourney()) {
    req.chain_id = $("chain").value;
  } else {
    req.seed_index = parseInt($("seed").value || "0", 10);
  }
  $("status").textContent = "模拟中…";
  try {
    const resp = await fetch("/api/sim/run_stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line) continue;
        const msg = JSON.parse(line);
        if (msg.type === "turn") {
          $("turns").appendChild(turnCard(msg.turn));
          $("status").textContent = `模拟中… turn ${msg.turn.turn}`;
        } else if (msg.type === "eval") {
          renderEval(msg);
          $("status").textContent = "完成 ✅";
        } else if (msg.type === "error") {
          $("status").textContent = "出错: " + msg.error;
        }
      }
    }
  } catch (e) {
    $("status").textContent = "失败: " + e;
  } finally {
    running = false;
    $("run").disabled = false;
  }
}

// ── 批量跑全部首问：选定画像，并发跑全部 seed，NDJSON 进度 + 末尾下载 xlsx ──
async function runAll() {
  if (runningAll) return;
  runningAll = true;
  $("run_all").disabled = true;

  const req = {
    env_base: $("env_base").value.trim(),
    simulator: currentSim(),
    persona_index: parseInt($("persona").value || "0", 10),
    max_turns: parseInt($("batch_max_turns").value || "12", 10),
    concurrency: parseInt($("concurrency").value || "4", 10),
  };
  if (!isJourney()) {
    let seed_start = null, seed_end = null;
    const range = $("seed_range").value.trim();
    if (range) {
      const m = range.match(/^(\d*)\s*-\s*(\d*)$/);
      if (m) {
        if (m[1]) seed_start = parseInt(m[1], 10);
        if (m[2]) seed_end = parseInt(m[2], 10);
      }
    }
    req.seed_start = seed_start;
    req.seed_end = seed_end;
  }
  $("batch_status").textContent = "批量跑中…";
  try {
    const resp = await fetch("/api/sim/run_all_stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line) continue;
        const msg = JSON.parse(line);
        if (msg.type === "episode") {
          const ep = msg.episode;
          const sc = ep.eval ? (ep.eval.final_score ?? ep.eval.average_score ?? ep.eval.score) : "-";
          $("batch_status").textContent =
            `已完成 ${msg.done}/${msg.total} · id=${ep.seed_index ?? ep.first_query}` +
            (ep.error ? ` [${ep.error}]` : ` score=${sc}`);
        } else if (msg.type === "done") {
          $("batch_status").textContent = `完成 ${msg.count} 个，下载中…`;
          const a = document.createElement("a");
          a.href = msg.url;
          a.download = "";
          document.body.appendChild(a);
          a.click();
          a.remove();
          $("batch_status").textContent = `完成 ${msg.count} 个，xlsx 已下载（浏览器下载栏）`;
        } else if (msg.type === "error") {
          $("batch_status").textContent = "出错: " + msg.error;
        }
      }
    }
  } catch (e) {
    $("batch_status").textContent = "失败: " + e;
  } finally {
    runningAll = false;
    $("run_all").disabled = false;
  }
}

$("run").addEventListener("click", run);
$("run_all").addEventListener("click", runAll);
$("clear").addEventListener("click", () => {
  $("turns").innerHTML = "";
  $("eval").classList.add("hidden");
  $("status").textContent = "已清空";
});
$("env_base").addEventListener("change", loadResources);
$("simulator").addEventListener("change", applyMode);
applyMode();
loadResources();