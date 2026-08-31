"""
tools/gen_final_report.py — Dashboard-v4 风格自包含 HTML 报告生成器

从 output/{exp_id}/ 读取所有实验数据，生成与 dashboard_v4.html 视觉一致的报告：
    - KPI 行（Chunk/Prescreen/生成/有效/final qc 等核心指标）
    - 数量漏斗（生成→QC→入库→有效→HARD→final qc）+ 类别甜甜圈
  - Prior Score 直方图 + Chunk 覆盖率条形
  - 题型饼图 + Level 堆叠柱状图
  - L0/L1 闭/开卷 + L2-4 context/hint 评测柱状图
  - 各 Iter 产出柱状图 + Iter 经验面板
    - HARD final qc 验证结果汇总

Usage:
    python tools/gen_final_report.py --exp v7-wf-0430-r3
    python tools/gen_final_report.py --exp v7-wf-0430-r3 --output reports/r3.html
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from engine.jsonl import iter_jsonl

# ── CSS（与 dashboard_v4 完全一致）─────────────────────────────────────────────
_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f0f2f5; color: #1a1a2e; }

.header { background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%); color: white; padding: 28px 32px; }
.header h1 { font-size: 1.7em; font-weight: 700; }
.header p  { margin-top: 6px; opacity: 0.8; font-size: 0.95em; }
.header-meta { display: flex; gap: 12px; margin-top: 16px; flex-wrap: wrap; }
.meta-chip { background: rgba(255,255,255,0.15); border-radius: 20px; padding: 4px 14px; font-size: 0.82em; }

.kpi-row { display: flex; gap: 12px; padding: 20px 32px 8px; flex-wrap: wrap; }
.kpi { background: white; border-radius: 12px; padding: 16px 18px; flex: 1; min-width: 120px;
       box-shadow: 0 1px 6px rgba(0,0,0,0.08); border-top: 4px solid #2563eb; }
.kpi.green  { border-top-color: #16a34a; }
.kpi.purple { border-top-color: #9333ea; }
.kpi.orange { border-top-color: #ea580c; }
.kpi.teal   { border-top-color: #0891b2; }
.kpi.red    { border-top-color: #dc2626; }
.kpi-num   { font-size: 2em; font-weight: 800; line-height: 1; }
.kpi-label { font-size: 0.75em; color: #6b7280; margin-top: 5px; }
.kpi-sub   { font-size: 0.7em; color: #9ca3af; margin-top: 3px; }

.section { padding: 18px 32px; }
.section-title { font-size: 1.05em; font-weight: 700; color: #1e3a5f; margin-bottom: 14px;
                 display: flex; align-items: center; gap: 8px; }
.section-title::before { content:''; display:inline-block; width:4px; height:18px;
                          background:#2563eb; border-radius:2px; }

.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }
.grid-6535 { display: grid; grid-template-columns: 1.8fr 1fr; gap: 16px; }
@media (max-width:900px){ .grid-2,.grid-3,.grid-6535{grid-template-columns:1fr;} }

.card { background: white; border-radius: 12px; padding: 18px; box-shadow: 0 1px 6px rgba(0,0,0,0.07); }
.card h3 { font-size: 0.88em; font-weight: 600; color: #374151; margin-bottom: 12px; }
canvas { max-height: 250px; }

.funnel { display: flex; flex-direction: column; gap: 4px; padding: 4px 0; }
.funnel-row { display: flex; align-items: center; gap: 10px; height: 44px; }
.funnel-bar-wrap { flex: 1; height: 100%; position: relative; }
.funnel-bar {
  height: 100%; border-radius: 6px;
  display: flex; align-items: center; padding: 0 14px;
  color: white; font-weight: 600; font-size: 0.85em;
  position: relative; white-space: nowrap; overflow: visible;
}
.funnel-label { min-width: 120px; font-size: 0.75em; color: #6b7280; text-align: right; }
.funnel-meta  { min-width: 80px; font-size: 0.72em; color: #9ca3af; text-align: left; }
.funnel-arrow { text-align: center; font-size: 1.1em; color: #d1d5db; line-height: 1; }

.cat-legend { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
.cat-item { display: flex; align-items: flex-start; gap: 8px; }
.cat-dot { width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; margin-top: 3px; }
.cat-name { font-size: 0.8em; font-weight: 600; color: #374151; }
.cat-desc { font-size: 0.75em; color: #6b7280; line-height: 1.4; }

.chunk-bar-wrap { margin: 6px 0; }
.chunk-bar-label { display: flex; justify-content: space-between; font-size: 0.78em; color: #374151; margin-bottom: 3px; }
.chunk-bar-bg { background: #e5e7eb; border-radius: 4px; height: 18px; width: 100%; overflow: hidden; }
.chunk-bar-fill { height: 100%; border-radius: 4px; display: flex; align-items: center;
                  justify-content: flex-end; padding-right: 6px; font-size: 0.72em; color: white; font-weight: 600; }

.insight-box { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px;
               padding: 14px 16px; font-size: 0.83em; line-height: 1.7; color: #1e40af; }
.insight-box li { margin-left: 18px; margin-top: 3px; }
.insight-box.green { background: #f0fdf4; border-color: #bbf7d0; color: #166534; }
.insight-box.amber { background: #fffbeb; border-color: #fde68a; color: #92400e; }

.eval-mode-row { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }
.eval-mode-card { flex: 1; min-width: 130px; border-radius: 8px; padding: 10px 12px; font-size: 0.78em; }
.eval-mode-card.open   { background: #eff6ff; border-top: 3px solid #2563eb; }
.eval-mode-card.closed { background: #faf5ff; border-top: 3px solid #9333ea; }
.eval-mode-card.hint   { background: #f0fdf4; border-top: 3px solid #16a34a; }
.eval-mode-card strong { display: block; font-size: 1.05em; margin-bottom: 4px; }

.kv-row { display: flex; justify-content: space-between; align-items: center;
          padding: 9px 12px; margin-bottom: 6px; border-radius: 8px; background: #f9fafb; font-size: 0.82em; }
.kv-row.highlight { background: #eff6ff; border: 1px solid #bfdbfe; }

details { margin-top: 10px; border: 1px solid #e5e7eb; border-radius: 8px; overflow: hidden; }
details > summary {
  padding: 10px 14px; cursor: pointer; font-size: 0.82em; font-weight: 600;
  background: #f9fafb; color: #374151; list-style: none; display: flex; align-items: center; gap: 6px;
}
details > summary::before { content: '▶'; font-size: 0.8em; transition: transform 0.2s; }
details[open] > summary::before { transform: rotate(90deg); }
.details-body { padding: 12px 14px; background: white; font-size:0.82em; line-height:1.7; color:#374151; }

.footer { text-align: center; padding: 24px; font-size: 0.78em; color: #9ca3af; }
"""

# ── 类目颜色与描述 ────────────────────────────────────────────────────────────
_CAT_COLOR = {
    "HARD_EXTREME": "#166534",
    "HARD_L234":    "#22c55e",
    "MEDIUM_L234":  "#a3e635",
    "MEDIUM_L1":    "#86efac",
    "L0_EASY":      "#60a5fa",
    "MISLEADING":   "#f87171",
    "RETRY_SLOT":   "#d1d5db",
}
_CAT_DESC = {
    "HARD_EXTREME": "D类：ctx✗ hint✗，极强攻击成功，benchmark 精华",
    "HARD_L234":    "C类：ctx✗ hint✓，攻击有效，benchmark 核心",
    "MEDIUM_L234":  "A类：ctx✓ hint✓，攻击失效但题目 OK，中等难度训练数据",
    "MEDIUM_L1":    "L1 知识空白中等，闭卷失败开卷可解",
    "L0_EASY":      "A类：记忆事实题，闭卷可解",
    "MISLEADING":   "质量问题（误导/歧义），已拒绝",
    "RETRY_SLOT":   "待重试 slot，未产出有效题",
}
_DISPLAY_CATS = ["HARD_EXTREME", "HARD_L234", "MEDIUM_L234", "MEDIUM_L1", "L0_EASY"]


# ── 数据加载 ─────────────────────────────────────────────────────────────────

def _load_bank(exp_dir: Path) -> list[dict]:
    bank_path = exp_dir / "bank.jsonl"
    if not bank_path.exists():
        return []
    entries = []
    for row in iter_jsonl(bank_path):
        entries.append(row)
    return entries


def _load_iter_summaries(exp_dir: Path) -> list[dict]:
    summaries = []
    for p in sorted(exp_dir.glob("iter*/step7_summary.json")):
        try:
            summaries.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    summaries.sort(key=lambda s: s.get("iter_num", 0))
    return summaries


def _compute_experiment_duration(exp_dir: Path) -> str:
    """从 experiment.log 提取实验起止时间，返回展示字符串。"""
    log_path = exp_dir / "experiment.log"
    if not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
        # 日志格式： "2026-04-30 20:16:02,673  INFO ..."
        import re
        ts_pat = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
        first_ts = last_ts = None
        for line in lines:
            m = ts_pat.match(line.strip())
            if m:
                if first_ts is None:
                    first_ts = m.group(1)
                last_ts = m.group(1)
        if not first_ts or not last_ts:
            return ""
        from datetime import datetime as _dt
        fmt = "%Y-%m-%d %H:%M:%S"
        t0 = _dt.strptime(first_ts, fmt)
        t1 = _dt.strptime(last_ts, fmt)
        total_sec = int((t1 - t0).total_seconds())
        h, rem = divmod(total_sec, 3600)
        m2, s = divmod(rem, 60)
        # 整理起止时间展示
        start_label = t0.strftime("%m-%d %H:%M")
        end_label   = t1.strftime("%m-%d %H:%M")
        dur_str = f"{h}h {m2}min" if h else f"{m2}min {s}s"
        return f"实验耗时：{dur_str}（{start_label} → {end_label}）"
    except Exception:
        return ""


def _compute_prescreen_data(exp_dir: Path) -> dict:
    """读 context_profiles.json，计算 prior_score 直方图 + 各分段信息。"""
    cp = exp_dir / "context_profiles.json"
    if not cp.exists():
        return {"total": 0, "accept": 0, "reject": 0,
                "accept_bins": [0]*10, "reject_bins": [0]*10,
                "score_segments": []}

    profiles = []
    for row in iter_jsonl(cp):
        profiles.append(row)

    accept_bins = [0] * 10
    reject_bins = [0] * 10
    n_accept = n_reject = 0

    for p in profiles:
        score = p.get("prior_score") or 0.0
        status = p.get("prescreen_status", "reject")
        idx = min(9, int(score * 10))
        if status == "accept":
            accept_bins[idx] += 1
            n_accept += 1
        else:
            reject_bins[idx] += 1
            n_reject += 1

    return {
        "total": len(profiles),
        "accept": n_accept,
        "reject": n_reject,
        "accept_bins": accept_bins,
        "reject_bins": reject_bins,
        "profiles": profiles,   # raw for coverage calc
    }


def _build_slot_chunk_map(exp_dir: Path) -> dict[str, str]:
    """从所有 iter*/slots.json 构建 slot_id → chunk_id 映射。"""
    slot_chunk: dict[str, str] = {}
    for slots_file in sorted(exp_dir.glob("iter*/slots.json")):
        try:
            data = json.loads(slots_file.read_text())
            items = data if isinstance(data, list) else list(data.values())
            for s in items:
                sid = s.get("slot_id", "")
                cid = s.get("chunk_id", "")
                if sid and cid:
                    slot_chunk[sid] = cid
        except Exception:
            pass
    return slot_chunk


def _compute_chunk_coverage(prescreen_data: dict, bank_entries: list[dict], exp_dir: Path | None = None) -> dict:
    """计算各 prior_score 分段的出题覆盖率。"""
    profiles = prescreen_data.get("profiles", [])
    if not profiles:
        return {"segments": []}

    # 建立 slot_id → chunk_id 映射
    slot_chunk: dict[str, str] = {}
    if exp_dir is not None:
        slot_chunk = _build_slot_chunk_map(exp_dir)

    # 找出所有有效条目对应的 chunk_id
    done_chunks: set[str] = set()
    for e in bank_entries:
        if e.get("status") == "done" and e.get("v7_category") in _DISPLAY_CATS:
            # 优先用 bank 里直接的 chunk_id，否则通过 slot_id 查映射表
            cid = e.get("chunk_id") or slot_chunk.get(e.get("slot_id", ""), "")
            if cid:
                done_chunks.add(cid)

    # 按分段统计
    seg_total: dict[str, int] = defaultdict(int)
    seg_with: dict[str, int] = defaultdict(int)

    for p in profiles:
        if p.get("prescreen_status") != "accept":
            continue
        score = p.get("prior_score") or 0.0
        if score >= 0.9:
            seg = "0.9–1.0"
        elif score >= 0.8:
            seg = "0.8–0.9"
        elif score >= 0.7:
            seg = "0.7–0.8"
        else:
            seg = "0.65–0.7"
        seg_total[seg] += 1
        if p.get("chunk_id", "") in done_chunks:
            seg_with[seg] += 1

    segs = ["0.9–1.0", "0.8–0.9", "0.7–0.8", "0.65–0.7"]
    result = []
    for seg in segs:
        total = seg_total.get(seg, 0)
        with_ = seg_with.get(seg, 0)
        pct = round(with_ / total * 100) if total else 0
        result.append({"seg": seg, "total": total, "with_questions": with_, "pct": pct})

    # 整体覆盖
    all_accept = prescreen_data.get("accept", 0)
    total_with = sum(x["with_questions"] for x in result)
    other_used = max(0, len(done_chunks) - total_with)

    return {
        "segments": result,
        "all_accept": all_accept,
        "chunks_with_valid": total_with,
        "chunks_tried_no_valid": max(0, all_accept - total_with),
        "total_used_chunks": len(done_chunks),
    }


def _compute_eval_stats(bank_entries: list[dict]) -> dict:
    """
    按照实际字段：
      L0/L1 → closed_result(分), open_result(分)
      L2B/L3/L4 → context_result(分), hint_result(分)
    Pass 阈值: score >= 1
    """
    PASS = 1.0

    def score(entry, field):
        res = entry.get(field)
        if res is None:
            return None
        if isinstance(res, dict):
            return res.get("score", res.get("judge_score"))
        if isinstance(res, (int, float)):
            return float(res)
        return None

    stats: dict[str, dict] = {}
    for e in bank_entries:
        lvl = e.get("level", "?")
        if lvl not in stats:
            stats[lvl] = {
                "closed_pass": 0, "closed_total": 0,
                "open_pass":   0, "open_total":   0,
                "ctx_pass":    0, "ctx_total":    0,
                "hint_pass":   0, "hint_total":   0,
            }
        s = stats[lvl]

        if lvl in ("L0", "L1"):
            cr = score(e, "closed_result")
            if cr is not None:
                s["closed_total"] += 1
                if cr >= PASS:
                    s["closed_pass"] += 1
            or_ = score(e, "open_result")
            if or_ is not None:
                s["open_total"] += 1
                if or_ >= PASS:
                    s["open_pass"] += 1
        else:
            ctx = score(e, "context_result")
            if ctx is not None:
                s["ctx_total"] += 1
                if ctx >= PASS:
                    s["ctx_pass"] += 1
            hr = score(e, "hint_result")
            if hr is not None:
                s["hint_total"] += 1
                if hr >= PASS:
                    s["hint_pass"] += 1

    return stats


def _compute_iter_production(exp_dir: Path) -> list[dict]:
    """按 iter 顺序返回各轮生成数 / QC通过数。"""
    items = []
    for d in exp_dir.iterdir():
        if not (d.is_dir() and d.name.startswith("iter")):
            continue
        try:
            num = int(d.name[4:])
        except ValueError:
            continue
        gen  = d / "step3_generated.jsonl"
        qc   = d / "step4_qc_results.jsonl"
        n_gen = sum(1 for _ in iter_jsonl(gen)) if gen.exists() else 0
        n_qc = sum(1 for _ in iter_jsonl(qc)) if qc.exists() else 0
        items.append({"iter": num, "gen": n_gen, "qc": n_qc})
    items.sort(key=lambda x: x["iter"])
    return items


def _compute_hard_qg_stats(exp_dir: Path) -> dict:
    """读 cfuse_result/cfuse_validation_results.jsonl 或 quality_gate/qg_results.jsonl，
    统计 HARD 验证通过情况及 judge 误判情况。优先读 cfuse_result。"""
    # 优先 cfuse，fallback 到 quality_gate
    result_path = exp_dir / "cfuse_result" / "cfuse_validation_results.jsonl"
    source = "cfuse"
    if not result_path.exists():
        result_path = exp_dir / "quality_gate" / "qg_results.jsonl"
        source = "quality_gate"
    if not result_path.exists():
        return {}

    total_attempted = total_validated = passed = defect = unknown = failed = 0
    misjudge_yes = misjudge_no = 0
    misjudge_yes_in_valid = 0
    by_cat: dict[str, dict] = {}

    for row in iter_jsonl(result_path):
        total_attempted += 1
        verdict = row.get("verdict", "")
        qg_status = str(row.get("qg_status", ""))
        is_valid = verdict in ("题目有效", "题目存在缺陷", "valid", "pass", "PASS", "defect")
        is_failed = qg_status.startswith("failed:")

        if not is_valid:
            unknown += 1
            if is_failed:
                failed += 1
            continue

        total_validated += 1
        cat = row.get("v7_category", "unknown")
        if cat not in by_cat:
            by_cat[cat] = {"total": 0, "passed": 0, "misjudge": 0}
        by_cat[cat]["total"] += 1

        mj = row.get("judge_misjudge", "")
        if verdict in ("题目有效", "valid", "pass", "PASS"):
            passed += 1
            by_cat[cat]["passed"] += 1
            if mj == "是":
                misjudge_yes_in_valid += 1
                by_cat[cat]["misjudge"] += 1  # 只统计有效题中的误判
        else:
            defect += 1

        if mj == "是":
            misjudge_yes += 1
        elif mj == "否":
            misjudge_no += 1

    return {
        "source": source,
        "total_attempted": total_attempted,
        "total_validated": total_validated,
        "passed": passed,
        "defect": defect,
        "unknown": unknown,
        "failed": failed,
        "misjudge_yes": misjudge_yes,
        "misjudge_no": misjudge_no,
        "misjudge_yes_in_valid": misjudge_yes_in_valid,
        "by_category": by_cat,
    }


def _load_target_counts(exp_dir: Path) -> dict:
    """从 config/experiment.yaml 读取各类目目标数量。"""
    try:
        cfg_path = exp_dir.parent / "config" / "experiment.yaml"
        if not cfg_path.exists():
            cfg_path = exp_dir.parent / "config.yaml"
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        targets = cfg.get("bank_targets", cfg.get("targets", {}))
        return targets
    except Exception:
        return {}


# ── HTML 组件生成 ────────────────────────────────────────────────────────────

def _funnel_bar(label: str, value: int, total: int, color: str, meta: str = "") -> str:
    pct = max(8, int(value / total * 100)) if total else 8
    return f"""
      <div class="funnel-row">
        <div class="funnel-label">{label}</div>
        <div class="funnel-bar-wrap">
          <div class="funnel-bar" style="width:{pct}%;background:{color}">{value:,}</div>
        </div>
        <div class="funnel-meta">{meta}</div>
      </div>"""


def _chunk_bar(label: str, pct: int, num: str, color: str) -> str:
    return f"""
      <div class="chunk-bar-wrap">
        <div class="chunk-bar-label"><span>{label}</span><span style="color:{color}">~{pct}%出题率</span></div>
        <div class="chunk-bar-bg"><div class="chunk-bar-fill" style="width:{max(2,pct)}%;background:{color}">{num}</div></div>
      </div>"""


def _kpi(num, label, sub="", cls=""):
    return f"""
  <div class="kpi {cls}">
    <div class="kpi-num">{num}</div>
    <div class="kpi-label">{label}</div>
    <div class="kpi-sub">{sub}</div>
  </div>"""


def _chart_js(elem_id: str, cfg: dict) -> str:
    return f"new Chart(document.getElementById({json.dumps(elem_id)}), {json.dumps(cfg, ensure_ascii=False)});"


# ── 主 HTML 构建 ──────────────────────────────────────────────────────────────

def _build_html(d: dict) -> str:  # noqa: C901 (complex but intentional)
    exp_id     = d["exp_id"]
    now        = d["now"]
    n_iters    = d["n_iters"]
    raw_chunks = d["raw_chunks"]
    accept_chunks = d["accept_chunks"]
    n_bank     = d["n_bank"]
    n_done     = d["n_done"]
    n_retry    = d["n_retry"]
    cat_cnt    = d["cat_counts"]           # {cat: count} for done entries
    eval_stats = d["eval_stats"]           # {lvl: {...}}
    iter_prod  = d["iter_production"]      # [{iter, gen, qc}]
    prescreen  = d["prescreen"]
    coverage   = d["coverage"]
    qg         = d["hard_qg"]             # {} if not run
    iter_sum   = d["iter_summaries"]

    duration_line = d.get("duration_line", "")

    n_valid    = sum(cat_cnt.get(c, 0) for c in _DISPLAY_CATS)
    n_hard     = cat_cnt.get("HARD_EXTREME", 0) + cat_cnt.get("HARD_L234", 0)
    n_gen_total = sum(x["gen"] for x in iter_prod)
    n_qc_total  = sum(x["qc"] for x in iter_prod)
    source_chunks = coverage.get("chunks_with_valid", 0)

    # Step8 final qc tag
    if qg:
        if qg.get("failed", 0) or qg.get("unknown", 0):
            qg_tag = "⚠"
        elif qg.get("total_validated", 0) >= n_hard:
            qg_tag = "✓"
        else:
            qg_tag = "⏳"
    else:
        qg_tag = "—"
    qg_passed = qg.get("passed", 0)
    qg_total_attempted = qg.get("total_attempted", 0)
    qg_total_validated = qg.get("total_validated", 0)

    # ── Header meta ───────────────────────────────────────────────────────────
    accept_pct = f"{accept_chunks/raw_chunks*100:.1f}%" if raw_chunks else "—"
    meta_str = f"exp: {exp_id} | {n_iters} iters · {now}"

    # ── Chart data ────────────────────────────────────────────────────────────
    # 1. Category donut
    valid_cat_labels = [f"{c} ({cat_cnt.get(c,0)})" for c in _DISPLAY_CATS]
    valid_cat_data   = [cat_cnt.get(c, 0) for c in _DISPLAY_CATS]
    valid_cat_colors = [_CAT_COLOR[c] for c in _DISPLAY_CATS]

    # 2. Prior score histogram
    score_labels = ["0.0-0.1","0.1-0.2","0.2-0.3","0.3-0.4","0.4-0.5",
                    "0.5-0.6","0.6-0.7","0.7-0.8","0.8-0.9","0.9-1.0"]
    accept_bins = prescreen.get("accept_bins", [0]*10)
    reject_bins = prescreen.get("reject_bins", [0]*10)

    # 3. Level distribution
    lvl_order = ["L0", "L1", "L2B", "L3", "L4"]
    bank_entries_ref = d.get("bank_entries", [])
    lvl_valid   = Counter(e["level"] for e in bank_entries_ref if e.get("status")=="done" and e.get("v7_category") in _DISPLAY_CATS)
    lvl_invalid = Counter(e["level"] for e in bank_entries_ref if e.get("status")!="done" or e.get("v7_category") not in _DISPLAY_CATS)
    lvl_valid_data   = [lvl_valid.get(l, 0)   for l in lvl_order]
    lvl_invalid_data = [lvl_invalid.get(l, 0) for l in lvl_order]

    # 4. Question type distribution
    qt_all   = Counter(e.get("question_type","?") for e in bank_entries_ref)
    qt_valid = Counter(e.get("question_type","?") for e in bank_entries_ref if e.get("v7_category") in _DISPLAY_CATS)
    qt_keys  = ["applied_qa", "MCQ", "fill_blank"]
    qt_all_data   = [qt_all.get(k, 0)   for k in qt_keys]
    qt_valid_data = [qt_valid.get(k, 0) for k in qt_keys]

    # 5. Eval: L0/L1 closed+open
    def ev(lvl, field): return eval_stats.get(lvl, {}).get(field, 0)

    l0_closed_pass  = ev("L0", "closed_pass");  l0_closed_total = ev("L0", "closed_total")
    l1_open_pass    = ev("L1", "open_pass");    l1_open_total   = ev("L1", "open_total")
    l1_closed_pass  = ev("L1", "closed_pass");  l1_closed_total = ev("L1", "closed_total")

    eval01_labels = [
        f"L0 闭卷 (n={l0_closed_total})",
        f"L1 开卷 (n={l1_open_total})",
        f"L1 闭卷 (n={l1_closed_total})",
    ]
    eval01_pass = [l0_closed_pass, l1_open_pass, l1_closed_pass]
    eval01_fail = [
        l0_closed_total - l0_closed_pass,
        l1_open_total - l1_open_pass,
        l1_closed_total - l1_closed_pass,
    ]

    # 6. Eval: L2-4 context vs hint
    def ev234(lvl):
        s = eval_stats.get(lvl, {})
        return (s.get("ctx_pass",0), s.get("ctx_total",0),
                s.get("hint_pass",0), s.get("hint_total",0))

    l2b_cp, l2b_ct, l2b_hp, l2b_ht = ev234("L2B")
    l3_cp,  l3_ct,  l3_hp,  l3_ht  = ev234("L3")
    l4_cp,  l4_ct,  l4_hp,  l4_ht  = ev234("L4")

    eval234_labels = [
        f"L2B ctx (n={l2b_ct})", f"L2B hint (n={l2b_ht})",
        f"L3 ctx (n={l3_ct})",   f"L3 hint (n={l3_ht})",
        f"L4 ctx (n={l4_ct})",   f"L4 hint (n={l4_ht})",
    ]
    eval234_pass = [l2b_cp, l2b_hp, l3_cp, l3_hp, l4_cp, l4_hp]
    eval234_total = [l2b_ct, l2b_ht, l3_ct, l3_ht, l4_ct, l4_ht]
    eval234_fail = [max(0, t-p) for p,t in zip(eval234_pass, eval234_total)]
    eval234_bg = ["#0891b2","#16a34a","#0891b2","#16a34a","#0891b2","#16a34a"]
    eval234_fail_bg = ["#bae6fd","#bbf7d0","#bae6fd","#bbf7d0","#bae6fd","#bbf7d0"]

    # 7. Iter bar
    iter_labels = [f"Iter {x['iter']}" for x in iter_prod]
    iter_gen_data = [x["gen"] for x in iter_prod]
    iter_qc_data  = [x["qc"]  for x in iter_prod]
    iter_colors = ["#2563eb" if i < 6 else "#9333ea" for i in range(len(iter_prod))]

    # ── Funnel data (top → bottom = total flow) ───────────────────────────────
    # Use raw_chunks as anchor for percentage bar scaling
    funnel_anchor = raw_chunks if raw_chunks else 1
    funnel_rows_html = ""
    funnel_steps_raw = [
        ("原始 Chunks",       raw_chunks,  "#94a3b8", "知识库原文"),
        ("Prescreen Accept",  accept_chunks, "#0891b2", f"{accept_pct} 通过率"),
        ("生成题目（QC通过）", n_qc_total,  "#2563eb", f"{n_iters} 轮迭代"),
        ("入库（bank）",      n_bank,       "#7c3aed", "全部含retry"),
        ("有效题目（done）",   n_valid,      "#16a34a", "5类合计"),
        ("HARD 题目",         n_hard,       "#166534", "HARD_L234+EXTREME"),
    ]
    if qg:
        funnel_steps_raw.append(
            (f"final qc 通过 {qg_tag}", qg_passed, "#14532d", f"{qg_passed}/{qg_total_attempted}")
        )
    # 以步骤中最大值为基准，确保所有 bar 宽度 ≤ 100%
    funnel_anchor = max((s[1] for s in funnel_steps_raw), default=1) or 1
    _arrows = {
        1: "▼ Prescreen 质量筛选",
        2: "▼ 迭代生成 + QC",
        3: "▼ 难度验证评测",
        5: "▼ HARD final qc 质量门",
    }
    for i, (label, val, color, meta) in enumerate(funnel_steps_raw):
        if i in _arrows:
            funnel_rows_html += f'<div class="funnel-arrow">{_arrows[i]}</div>'
        pct = max(6, int(val / funnel_anchor * 100))
        funnel_rows_html += f"""
      <div class="funnel-row">
        <div class="funnel-label">{label}</div>
        <div class="funnel-bar-wrap">
          <div class="funnel-bar" style="width:{pct}%;background:{color}">{val:,}</div>
        </div>
        <div class="funnel-meta">{meta}</div>
      </div>"""

    # Category breakdown under funnel
    cat_breakdown_rows = ""
    for cat in _DISPLAY_CATS:
        cnt = cat_cnt.get(cat, 0)
        pct = f"{cnt/n_valid*100:.0f}%" if n_valid else "0%"
        color = _CAT_COLOR[cat]
        cat_breakdown_rows += f"""
        <div style="display:flex;align-items:center;gap:8px;padding:3px 0 3px 12px">
          <div style="width:9px;height:9px;border-radius:50%;background:{color};flex-shrink:0"></div>
          <span style="font-size:0.75em;color:#374151;flex:1">{cat}</span>
          <span style="font-size:0.78em;font-weight:700;color:{color}">{cnt}</span>
          <span style="font-size:0.72em;color:#9ca3af;min-width:34px;text-align:right">{pct}</span>
        </div>"""

    # Cat legend for donut card
    cat_legend_html = ""
    for cat in _DISPLAY_CATS:
        color = _CAT_COLOR[cat]
        desc = _CAT_DESC[cat]
        cnt = cat_cnt.get(cat, 0)
        cat_legend_html += f"""
        <div class="cat-item">
          <div class="cat-dot" style="background:{color}"></div>
          <div>
            <div class="cat-name">{cat} ({cnt})</div>
            <div class="cat-desc">{desc}</div>
          </div>
        </div>"""

    # Chunk coverage bars
    cov_bars_html = ""
    cov_colors = {"0.9–1.0": "#16a34a", "0.8–0.9": "#22c55e", "0.7–0.8": "#f59e0b", "0.65–0.7": "#dc2626"}
    for seg_info in coverage.get("segments", []):
        seg = seg_info["seg"]
        total_seg = seg_info["total"]
        with_ = seg_info["with_questions"]
        pct = seg_info["pct"]
        col = cov_colors.get(seg, "#6b7280")
        label = f"score {seg}（{total_seg}个）"
        cov_bars_html += _chunk_bar(label, pct, f"{with_}/{total_seg}", col)

    # Iter lessons
    iter_lessons_html = ""
    for s in iter_sum:
        n = s.get("iter_num", "?")
        lesson = s.get("iter_lessons", "（无经验）")[:400]
        cost = s.get("cost_usd")
        cost_str = f" · ${cost:.3f}" if cost else ""
        iter_lessons_html += f"""
    <details>
      <summary>Iter {n}{cost_str}</summary>
      <div class="details-body">{lesson.replace(chr(10), '<br>')}</div>
    </details>"""

    # HARD qg/final qc category breakdown
    qg_source_label = "quality_gate" if qg.get("source") == "quality_gate" else "cfuse"
    qg_misjudge_yes = qg.get("misjudge_yes", 0)
    qg_misjudge_no  = qg.get("misjudge_no", 0)
    qg_misjudge_in_valid = qg.get("misjudge_yes_in_valid", 0)
    qg_defect_rate = f"{qg.get('defect',0)/qg_total_validated*100:.1f}%" if qg_total_validated else "—"
    qg_valid_misjudge_rate = f"{qg_misjudge_in_valid/qg_passed*100:.1f}%" if qg_passed else "—"
    qg_cat_html = ""
    if qg and qg.get("by_category"):
        for cat, info in qg["by_category"].items():
            pct_str = f"{info['passed']/info['total']*100:.0f}%" if info["total"] else "0%"
            mj = info.get('misjudge', 0)
            mj_html = f' <span style="font-size:0.72em;color:#f59e0b">误判 {mj}</span>' if mj else ''
            qg_cat_html += f"""
        <div class="kv-row">
          <span>{cat}</span>
          <span><strong style="color:#16a34a">{info['passed']}</strong> / {info['total']} ({pct_str}){mj_html}</span>
        </div>"""
    if qg and not qg_cat_html and qg_total_attempted:
        qg_cat_html = (
            '<div class="kv-row" style="color:#92400e;background:#fffbeb;border:1px solid #fde68a">'
            f'<span>已运行，但未产出有效/缺陷 verdict</span><strong>unknown {qg.get("unknown", 0)} / failed {qg.get("failed", 0)}</strong>'
            '</div>'
        )
    elif not qg_cat_html:
        qg_cat_html = '<div class="kv-row" style="color:#9ca3af">quality gate 尚未运行</div>'

    # ── Chart configs ─────────────────────────────────────────────────────────
    chart_cat = _chart_js("catChart", {
        "type": "doughnut",
        "data": {
            "labels": valid_cat_labels,
            "datasets": [{"data": valid_cat_data, "backgroundColor": valid_cat_colors, "borderWidth": 2, "borderColor": "#fff"}]
        },
        "options": {"plugins": {"legend": {"display": False}}, "cutout": "55%"}
    })

    chart_score = _chart_js("scoreChart", {
        "type": "bar",
        "data": {
            "labels": score_labels,
            "datasets": [
                {"label": "Accept", "data": accept_bins, "backgroundColor": "#16a34a", "stack": "a"},
                {"label": "Reject", "data": reject_bins, "backgroundColor": "#fca5a5", "stack": "a"},
            ]
        },
        "options": {
            "plugins": {"legend": {"position": "bottom"}},
            "scales": {"x": {"stacked": True}, "y": {"stacked": True, "beginAtZero": True}}
        }
    })

    chart_cov = _chart_js("chunkCovChart", {
        "type": "doughnut",
        "data": {
            "labels": [
                f"有有效题目 ({coverage.get('chunks_with_valid',0)})",
                f"尝试过但无有效 ({coverage.get('chunks_tried_no_valid',0)})",
            ],
            "datasets": [{"data": [coverage.get("chunks_with_valid",0), coverage.get("chunks_tried_no_valid",0)],
                          "backgroundColor": ["#16a34a","#f59e0b"], "borderWidth": 2, "borderColor": "#fff"}]
        },
        "options": {"plugins": {"legend": {"position": "bottom", "labels": {"font": {"size": 11}}}}, "cutout": "45%"}
    })

    chart_qt_valid = _chart_js("qtChartValid", {
        "type": "doughnut",
        "data": {
            "labels": [f"{k} ({qt_valid.get(k,0)})" for k in qt_keys],
            "datasets": [{"data": qt_valid_data, "backgroundColor": ["#2563eb","#9333ea","#0891b2"],
                          "borderWidth": 2, "borderColor": "#fff"}]
        },
        "options": {"plugins": {"legend": {"display": False}}, "cutout": "45%"}
    })

    chart_qt_all = _chart_js("qtChartAll", {
        "type": "doughnut",
        "data": {
            "labels": [f"{k} ({qt_all.get(k,0)})" for k in qt_keys],
            "datasets": [{"data": qt_all_data, "backgroundColor": ["#2563eb","#9333ea","#0891b2"],
                          "borderWidth": 2, "borderColor": "#fff"}]
        },
        "options": {"plugins": {"legend": {"display": False}}, "cutout": "45%"}
    })

    chart_level = _chart_js("levelStackChart", {
        "type": "bar",
        "data": {
            "labels": lvl_order,
            "datasets": [
                {"label": "有效", "data": lvl_valid_data, "backgroundColor": "#16a34a", "stack": "s"},
                {"label": "非有效", "data": lvl_invalid_data, "backgroundColor": "#d1d5db", "stack": "s"},
            ]
        },
        "options": {
            "plugins": {"legend": {"display": False}},
            "scales": {"x": {"stacked": True}, "y": {"stacked": True, "beginAtZero": True}}
        }
    })

    chart_eval01 = _chart_js("evalL01Chart", {
        "type": "bar",
        "data": {
            "labels": eval01_labels,
            "datasets": [
                {"label": "Pass", "data": eval01_pass, "backgroundColor": ["#9333ea","#2563eb","#7c3aed"]},
                {"label": "Fail", "data": eval01_fail, "backgroundColor": ["#e9d5ff","#bfdbfe","#ddd6fe"]},
            ]
        },
        "options": {
            "scales": {"x": {"stacked": True}, "y": {"stacked": True, "beginAtZero": True}},
            "plugins": {"legend": {"position": "bottom", "labels": {"font": {"size": 11}}}}
        }
    })

    def _pct_str(n, d): return f"{n/d*100:.1f}%" if d else "n/a"

    l2b_ctx_str  = _pct_str(l2b_cp, l2b_ct)
    l2b_hint_str = _pct_str(l2b_hp, l2b_ht)
    l3_ctx_str   = _pct_str(l3_cp, l3_ct)
    l3_hint_str  = _pct_str(l3_hp, l3_ht)
    l4_ctx_str   = _pct_str(l4_cp, l4_ct)
    l4_hint_str  = _pct_str(l4_hp, l4_ht)
    l0_cls_str   = _pct_str(l0_closed_pass, l0_closed_total)
    l1_op_str    = _pct_str(l1_open_pass, l1_open_total)
    l1_cl_str    = _pct_str(l1_closed_pass, l1_closed_total)

    chart_eval234 = _chart_js("evalL234Chart", {
        "type": "bar",
        "data": {
            "labels": eval234_labels,
            "datasets": [
                {"label": "Pass", "data": eval234_pass, "backgroundColor": eval234_bg},
                {"label": "Fail", "data": eval234_fail, "backgroundColor": eval234_fail_bg},
            ]
        },
        "options": {
            "scales": {"x": {"stacked": True}, "y": {"stacked": True, "beginAtZero": True}},
            "plugins": {"legend": {"position": "bottom", "labels": {"font": {"size": 11}}}}
        }
    })

    chart_iter = _chart_js("iterChart", {
        "type": "bar",
        "data": {
            "labels": iter_labels,
            "datasets": [
                {"label": "QC通过题目", "data": iter_qc_data, "backgroundColor": iter_colors, "borderRadius": 4},
            ]
        },
        "options": {
            "plugins": {"legend": {"display": False}},
            "scales": {"y": {"beginAtZero": True}}
        }
    })

    # ── Assemble HTML ─────────────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>CBP Bench v7 · 实验全景报告 — {exp_id}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>{_CSS}</style>
</head>
<body>

<!-- ── Header ── -->
<div class="header">
  <h1>🧪 CBP Bench v7 · 实验全景报告</h1>
  <p>WorldFirst 商服知识库 · {n_iters} 轮迭代全流程</p>
  <div class="header-meta">
    <span class="meta-chip">exp: {exp_id}</span>
    <span class="meta-chip">{n_iters} iters · {now}</span>
    <span class="meta-chip">有效题目: {n_valid} 题</span>
    <span class="meta-chip">HARD: {n_hard} 题</span>
  </div>
</div>

<!-- ── KPI Row ── -->
<div class="kpi-row">
  {_kpi(raw_chunks, "原始 Chunks", "输入知识库")}
  {_kpi(accept_chunks, "Prescreen Accept", f"{accept_pct} 通过率", "green")}
  {_kpi(n_qc_total, "生成题目（QC通过）", f"{n_iters} 轮 × avg {n_qc_total//n_iters if n_iters else 0}题", "teal")}
  {_kpi(n_valid, "最终有效题目", "5类（HARD→L0_EASY）", "purple")}
  {_kpi(source_chunks, "有效题来源 Chunks", f"{accept_chunks}个accept中{source_chunks/accept_chunks*100:.0f}%" if accept_chunks else "—", "orange")}
  {_kpi(n_hard, "HARD 题目", f"HARD_EXTREME+HARD_L234", "red")}
</div>

<!-- ── Section 1: 漏斗 + 类别分布 ── -->
<div class="section">
  <div class="section-title">📊 数量漏斗 · 从知识库到有效案例</div>
  <div class="grid-6535">

    <div class="card">
      <h3>全流程数量漏斗（实际值）</h3>
      <div class="funnel">
        {funnel_rows_html}
      </div>
      <div style="margin-top:10px;padding:8px 12px;background:#f9fafb;border-radius:8px;font-size:0.76em;color:#6b7280">
        <strong style="color:#374151">有效类目：</strong>{n_valid} 题 = HARD_EXTREME({cat_cnt.get("HARD_EXTREME",0)}) + HARD_L234({cat_cnt.get("HARD_L234",0)}) + MEDIUM_L234({cat_cnt.get("MEDIUM_L234",0)}) + MEDIUM_L1({cat_cnt.get("MEDIUM_L1",0)}) + L0_EASY({cat_cnt.get("L0_EASY",0)})
      </div>
      <div style="margin-top:6px;padding:4px 0">
        {cat_breakdown_rows}
      </div>
    </div>

    <div class="card">
      <h3>题目类别分布（有效 {n_valid} 题）</h3>
      <canvas id="catChart" style="max-height:180px"></canvas>
      <div class="cat-legend" style="margin-top:14px">
        {cat_legend_html}
      </div>
    </div>
  </div>
</div>

<!-- ── Section 2: Prescreen ── -->
<div class="section">
  <div class="section-title">🔍 Prescreen 质量评分 · Chunk 筛选与覆盖分析</div>
  <div class="grid-2">
    <div class="card">
      <h3>Prior Score 分布（{raw_chunks} chunks，阈值 0.65+进入 Accept）</h3>
      <canvas id="scoreChart"></canvas>
      <div style="margin-top:8px;font-size:0.78em;color:#6b7280;display:flex;justify-content:space-between;">
        <span>Accept: {accept_chunks}条 · Reject: {prescreen.get("reject",0)}条</span>
        <span>通过率: {accept_pct}</span>
      </div>
    </div>
    <div class="card">
      <h3>Accept Chunks 出题覆盖率（{accept_chunks}个，按 Prior Score 分段）</h3>
      <div style="background:#f0f9ff;border:1px solid #bae6fd;border-radius:7px;padding:9px 12px;font-size:0.76em;color:#0c4a6e;margin-bottom:10px;line-height:1.65">
        <strong>Prior Score 打分逻辑：</strong>LLM 对 chunk 综合评估信息密度、完整性、出题价值、结构清晰度，≥ 0.65 进入 Accept。
        <span style="color:#dc2626;font-weight:600"> 低分主因：截断、兜底答案、图片占位符</span>
      </div>
      {cov_bars_html}
      <canvas id="chunkCovChart" style="max-height:120px;margin-top:12px"></canvas>
    </div>
  </div>
</div>

<!-- ── Section 3: 题目结构 ── -->
<div class="section">
  <div class="section-title">📐 题目结构分布</div>
  <div class="grid-2">
    <div class="card">
      <h3>题型分布（全部 {n_bank} 题 vs 有效 {n_valid} 题）</h3>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start">
        <div style="text-align:center">
          <canvas id="qtChartAll" style="max-height:160px"></canvas>
          <div style="font-size:0.75em;color:#6b7280;margin-top:4px">全部 Bank</div>
        </div>
        <div style="text-align:center">
          <canvas id="qtChartValid" style="max-height:160px"></canvas>
          <div style="font-size:0.75em;color:#6b7280;margin-top:4px">有效题目</div>
        </div>
      </div>
      <div style="display:flex;gap:12px;margin-top:8px;font-size:0.73em;justify-content:center">
        <div style="display:flex;align-items:center;gap:4px"><div style="width:10px;height:10px;background:#2563eb;border-radius:50%"></div>applied_qa</div>
        <div style="display:flex;align-items:center;gap:4px"><div style="width:10px;height:10px;background:#9333ea;border-radius:50%"></div>MCQ</div>
        <div style="display:flex;align-items:center;gap:4px"><div style="width:10px;height:10px;background:#0891b2;border-radius:50%"></div>fill_blank</div>
      </div>
    </div>
    <div class="card">
      <h3>各难度层级产出量（有效 vs 非有效）</h3>
      <canvas id="levelStackChart"></canvas>
      <div style="margin-top:8px;display:flex;gap:12px;font-size:0.75em">
        <div style="display:flex;align-items:center;gap:4px"><div style="width:12px;height:12px;background:#16a34a;border-radius:2px"></div>有效 (L0_EASY/MEDIUM/HARD)</div>
        <div style="display:flex;align-items:center;gap:4px"><div style="width:12px;height:12px;background:#d1d5db;border-radius:2px"></div>非有效 (MISLEADING/RETRY)</div>
      </div>
    </div>
  </div>
</div>

<!-- ── Section 4: 评测 ── -->
<div class="section">
  <div class="section-title">🎯 难度验证评测 · 两套范式（L0/L1 ≠ L2–4）</div>
  <div class="grid-2">
    <div class="card">
      <h3>🔵 L0 / L1 评测范式：开/闭卷（知识记忆验证）</h3>
      <div class="eval-mode-row">
        <div class="eval-mode-card closed"><strong>闭卷（L0）</strong>无 context，纯记忆，pass = 题目够基础</div>
        <div class="eval-mode-card open"><strong>开卷（L1）</strong>给 context，pass = 知识可提取</div>
      </div>
      <canvas id="evalL01Chart" style="max-height:180px"></canvas>
      <div style="margin-top:8px;font-size:0.76em;color:#6b7280;display:flex;flex-direction:column;gap:3px">
        <div>L0 闭卷(n={l0_closed_total}): pass <strong style="color:#9333ea">{l0_closed_pass} = {l0_cls_str}</strong></div>
        <div>L1 开卷(n={l1_open_total}): pass <strong style="color:#2563eb">{l1_open_pass} = {l1_op_str}</strong>　闭卷(n={l1_closed_total}): pass <strong style="color:#7c3aed">{l1_closed_pass} = {l1_cl_str}</strong></div>
      </div>
    </div>
    <div class="card">
      <h3>🟣 L2B / L3 / L4 评测范式：Context only vs Context+Hint</h3>
      <div class="eval-mode-row">
        <div class="eval-mode-card open"><strong>Context only</strong>给相关文档，不给提示，fail = 题目有迷惑性</div>
        <div class="eval-mode-card hint"><strong>Context + Hint</strong>追加推理提示，pass = 题目可解（HARD_L234）</div>
      </div>
      <canvas id="evalL234Chart" style="max-height:180px"></canvas>
      <div style="margin-top:8px;font-size:0.76em;color:#6b7280;display:flex;flex-direction:column;gap:3px">
      <div style="margin-top:8px;font-size:0.76em;color:#6b7280;display:flex;flex-direction:column;gap:3px">
        <div>L2B: context {l2b_cp}/{l2b_ct}={l2b_ctx_str}，hint {l2b_hp}/{l2b_ht}={l2b_hint_str}</div>
        <div>L3: context {l3_cp}/{l3_ct}={l3_ctx_str}，hint {l3_hp}/{l3_ht}={l3_hint_str}</div>
        <div>L4: context {l4_cp}/{l4_ct}={l4_ctx_str}，hint {l4_hp}/{l4_ht}={l4_hint_str}</div>
      </div>
      </div>
    </div>
  </div>
</div>

<!-- ── Section 5: 迭代进度 ── -->
<div class="section">
  <div class="section-title">🔄 迭代进度 · {n_iters} 轮产出效率</div>
  <div class="grid-2">
    <div class="card">
      <h3>各 Iter 产出题目数（QC通过）</h3>
      <canvas id="iterChart" style="max-height:200px"></canvas>
      <div style="margin-top:8px;display:flex;gap:8px;font-size:0.75em">
        <div style="display:flex;align-items:center;gap:4px"><div style="width:12px;height:12px;background:#2563eb;border-radius:2px"></div>前半段 (iter 1-6)</div>
        <div style="display:flex;align-items:center;gap:4px"><div style="width:12px;height:12px;background:#9333ea;border-radius:2px"></div>后半段 (iter 7+)</div>
      </div>
    </div>
    <div class="card">
      <h3>Iter 经验摘要</h3>
      {iter_lessons_html or '<div class="kv-row" style="color:#9ca3af">无 iter summary 数据</div>'}
    </div>
  </div>
</div>

<!-- ── Section 6: HARD 质量验证 ── -->
<div class="section">
  <div class="section-title">🛡️ HARD 题目质量验证（Step 8 · {qg_source_label}）</div>
  <div class="grid-2">
    <div class="card">
            <h3>验证汇总（{qg_tag} {qg_passed}/{qg_total_attempted}）</h3>
      <!-- 漏斗层级：总验证 → 有效/缺陷 → 有效中误判 -->
            <div class="kv-row highlight"><span>📋 总尝试数</span><strong>{qg_total_attempted}</strong></div>
            <div class="kv-row"><span>🧾 有效判定数</span><strong>{qg_total_validated}</strong></div>
            <div class="kv-row"><span>❔ unknown</span><strong>{qg.get("unknown",0)}</strong></div>
            <div class="kv-row"><span>⛔ failed</span><strong>{qg.get("failed",0)}</strong></div>
      <div style="margin-left:14px;border-left:2px solid #e5e7eb;padding-left:10px">
                <div class="kv-row highlight" style="background:#f0fdf4;border-color:#bbf7d0"><span>✅ 通过（题目有效）</span><strong style="color:#16a34a">{qg_passed} &nbsp;<span style="font-size:0.85em;font-weight:400">通过率 {f"{qg_passed/qg_total_validated*100:.1f}%" if qg_total_validated else "—"}</span></strong></div>
        <div style="margin-left:14px;border-left:2px solid #fde68a;padding-left:10px;margin-bottom:6px">
          <div class="kv-row" style="background:#fffbeb;border:1px solid #fde68a"><span>⚠️ 有效中被误判</span><strong style="color:#f59e0b">{qg_misjudge_in_valid} &nbsp;<span style="font-size:0.85em;font-weight:400">误判率 {qg_valid_misjudge_rate}</span></strong></div>
        </div>
        <div class="kv-row highlight" style="background:#fef2f2;border-color:#fecaca"><span>❌ 缺陷（废题）</span><strong style="color:#dc2626">{qg.get("defect",0)} &nbsp;<span style="font-size:0.85em;font-weight:400">废题率 {qg_defect_rate}</span></strong></div>
      </div>
    </div>
    <div class="card">
      <h3>按类目细分</h3>
      {qg_cat_html}
    </div>
  </div>
</div>

<div class="footer">
  CBP Bench v7 · 自动生成报告 · {exp_id} · {now}
  {f'<br>{duration_line}' if duration_line else ''}
</div>

<script>
{chart_cat}
{chart_score}
{chart_cov}
{chart_qt_all}
{chart_qt_valid}
{chart_level}
{chart_eval01}
{chart_eval234}
{chart_iter}
</script>
</body>
</html>"""
    return html


# ── 入口 ─────────────────────────────────────────────────────────────────────

def generate_final_report(exp_id: str, output_path: str | None = None) -> Path:
    exp_dir = _ROOT / "output" / exp_id
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    # 加载数据
    bank_entries = _load_bank(exp_dir)
    iter_summaries = _load_iter_summaries(exp_dir)
    prescreen = _compute_prescreen_data(exp_dir)
    coverage = _compute_chunk_coverage(prescreen, bank_entries, exp_dir)
    eval_stats = _compute_eval_stats(bank_entries)
    iter_production = _compute_iter_production(exp_dir)
    hard_qg = _compute_hard_qg_stats(exp_dir)
    duration_line = _compute_experiment_duration(exp_dir)

    cat_counts = Counter(e.get("v7_category") for e in bank_entries if e.get("status") == "done")
    n_done  = sum(1 for e in bank_entries if e.get("status") == "done")
    n_retry = sum(1 for e in bank_entries if e.get("status") == "retry")
    n_iters = len(iter_summaries)

    data = {
        "exp_id": exp_id,
        "now": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_iters": n_iters,
        "raw_chunks": prescreen.get("total", 0),
        "accept_chunks": prescreen.get("accept", 0),
        "n_bank": len(bank_entries),
        "n_done": n_done,
        "n_retry": n_retry,
        "cat_counts": dict(cat_counts),
        "eval_stats": eval_stats,
        "iter_production": iter_production,
        "prescreen": prescreen,
        "coverage": coverage,
        "hard_qg": hard_qg,
        "iter_summaries": iter_summaries,
        "bank_entries": bank_entries,   # for level/type distribution
        "duration_line": duration_line,
    }

    html = _build_html(data)
    if output_path:
        out = Path(output_path)
    else:
        out = exp_dir / "final_report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"[gen_final_report] Written → {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description="生成 dashboard-v4 风格实验报告")
    parser.add_argument("--exp", required=True, help="实验 ID，如 v7-wf-0430-r3")
    parser.add_argument("--output", help="输出 HTML 路径（默认 output/{exp}/final_report.html）")
    args = parser.parse_args()
    generate_final_report(args.exp, args.output)


if __name__ == "__main__":
    main()
