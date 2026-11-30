"""정량 평가 그래프 (docs/quantitative_eval.md의 G1·G2·G3·G4).

    .venv\\Scripts\\python -X utf8 tools\\eval_figures.py              # 가장 최근 E1 결과 + 모션 지표
    .venv\\Scripts\\python -X utf8 tools\\eval_figures.py --e1 results\\eval\\e1_x_summary.json

결과: results/eval/fig_g1_motion.png, fig_g2_outcomes.png, fig_g3_categories.png, fig_g4_latency.png
색: 참고 팔레트(categorical 1–3: 파랑·주황·청록, 상태: good·warning·critical). 글자는 잉크 색, 색은 막대만.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eval"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"R": "#2a78d6", "RL": "#eb6834", "L": "#1baf7a"}          # 고정 순서 (규칙만 · 규칙+LLM · LLM만)
NAMES = {"R": "규칙만", "RL": "규칙+LLM (지금)", "L": "LLM만"}
OUTCOME = {"correct": ("정답", "#0ca30c"), "reask": ("되묻기 (안전한 실패)", "#fab219"), "wrong": ("오답", "#d03b3b")}

plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold"})


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---- E1: 문장 이해 ---------------------------------------------------------------------------------------
def g2_outcomes(summary: dict, path: Path) -> None:
    systems = [s for s in ("R", "RL", "L") if s in summary["systems"]]
    fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.75 * len(systems)))
    n = summary["n"]
    for row, s in enumerate(reversed(systems)):
        left = 0.0
        for key, (label, color) in OUTCOME.items():
            v = summary["systems"][s][key] / n * 100
            ax.barh(row, v, left=left, height=0.55, color=color, edgecolor=SURFACE, linewidth=2)
            if v >= 6:
                ax.text(left + v / 2, row, f"{v:.0f}%", ha="center", va="center", color=INK, fontsize=10)
            left += v
    ax.set_yticks(range(len(systems)), [NAMES[s] for s in reversed(systems)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("문장 비율 (%)")
    ax.set_title(f"손님 말 이해: 정답·되묻기·오답 (문장 {n}개)", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in OUTCOME.values()]
    ax.legend(handles, [lab for lab, _ in OUTCOME.values()], ncol=3, frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.02 + 0.12 / len(systems)), fontsize=10)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def g3_categories(summary: dict, path: Path) -> None:
    systems = [s for s in ("R", "RL", "L") if s in summary["systems"]]
    cats = list(summary["by_category"].keys())
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(cats) * len(systems) / 2 + 1.6))
    h = 0.8 / len(systems)
    for i, s in enumerate(systems):
        ys = [len(cats) - 1 - c + (len(systems) - 1 - i) * h - 0.4 + h / 2 for c in range(len(cats))]
        vals = [summary["by_category"][c][s] * 100 for c in cats]
        ax.barh(ys, vals, height=h * 0.9, color=SERIES[s], edgecolor=SURFACE, linewidth=1, label=NAMES[s])
        for y, v in zip(ys, vals):
            if v < 1:
                ax.text(1, y, "0%", va="center", ha="left", fontsize=8, color=INK2)  # 0% 막대는 보이지 않으므로 글자로
    ax.set_yticks(range(len(cats) - 1, -1, -1),
                  [f"{c} {summary['by_category'][c]['name']} (n={summary['by_category'][c]['n']})" for c in cats])
    ax.set_xlim(0, 100)
    ax.set_xlabel("정답률 (%)")
    ax.set_title("범주별 정답률", loc="left", pad=30)
    ax.legend(frameon=False, ncol=len(systems), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def g4_latency(rows: list[dict], path: Path) -> None:
    systems = [s for s in ("R", "RL", "L") if rows and f"{s}_ms" in rows[0]]
    fig, ax = plt.subplots(figsize=(8.5, 1.2 + 0.7 * len(systems)))
    def ms(r: dict, s: str) -> float:
        if s == "RL":  # 규칙 시간 + (LLM에 물었으면) 그 LLM 시간 (예전 결과는 RL_ms를 정수로 반올림해 두었다)
            return float(r["R_ms"]) + (float(r["L_ms"]) if str(r.get("RL_llm")) == "True" else 0.0)
        return float(r[f"{s}_ms"])

    for row, s in enumerate(reversed(systems)):
        xs = [max(ms(r, s), 0.1) for r in rows if r.get(f"{s}_ms") not in (None, "")]
        jitter = [row + ((i * 37) % 21 - 10) / 60 for i in range(len(xs))]
        ax.scatter(xs, jitter, s=14, color=SERIES[s], alpha=0.55, edgecolors="none")
        med = statistics.median(xs)
        ax.plot([med, med], [row - 0.3, row + 0.3], color=INK, linewidth=2)
        ax.text(med, row + 0.36, f"중앙값 {med:.0f} ms" if med >= 1 else f"중앙값 {med:.1f} ms",
                ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1000", "10000"])
    ax.minorticks_off()
    ax.set_yticks(range(len(systems)), [NAMES[s] for s in reversed(systems)])
    ax.set_xlabel("문장 하나 처리 시간 (ms, 로그 눈금)")
    ax.set_title("처리 시간", loc="left", pad=18)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def g5_before_after(before: dict, after: dict, path: Path) -> None:
    """같은 새 문장 세트에서 고치기 전·후 (지금 시스템 = 규칙+LLM): 정답률과 잡담을 행동으로 받은 비율."""
    metrics = [("정답률 (%)", lambda s: s["systems"]["RL"]["correct_rate"] * 100),
               ("잡담을 주문·결제 등으로 받음 (%)",
                lambda s: s["systems"]["RL"]["chatter_acted"] / max(s["systems"]["RL"]["chatter_n"], 1) * 100)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (title, fn) in zip(axes, metrics):
        vals = [fn(before), fn(after)]
        bars = ax.bar([0, 1], vals, width=0.55, color=[GRID, SERIES["RL"]], edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks([0, 1], ["고치기 전", "고친 뒤"])
        ax.set_ylim(0, 110)
        ax.set_title(title, loc="left", fontsize=12)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"새 문장 {after['n']}개에서 지금 시스템(규칙+LLM): 고치기 전 → 고친 뒤", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def e2_tasks(csv_path: Path, path: Path) -> None:
    """E2 과제별 첫 시도 성공·재시도 후 성공·도움 받은 성공·실패·제외 (analyze_logs.py --goals [--spoken]의 CSV)."""
    rows = [r for r in csv.DictReader(csv_path.open(encoding="utf-8-sig")) if r.get("e2_result")]
    if not rows:
        return

    def kind(r: dict[str, str]) -> str:
        if r["e2_result"] == "success":
            return "recovered" if r.get("e2_path") == "recovered" else "first_try"
        return r["e2_result"]

    keys = sorted({(r["task"], r.get("llm", "")) for r in rows})
    colors = {"first_try": ("첫 시도 성공", "#0ca30c"), "recovered": ("재시도 후 성공", "#fab219"),
              "assisted": ("도움 받은 성공", "#ec835a"), "fail": ("실패", "#d03b3b"), "excluded": ("제외", "#b4b8bf")}
    present = [key for key in colors if any(kind(r) == key for r in rows)]
    fig, ax = plt.subplots(figsize=(8.5, 1.2 + 0.55 * len(keys)))
    for row, (task, llm) in enumerate(reversed(keys)):
        items = [r for r in rows if (r["task"], r.get("llm", "")) == (task, llm)]
        left = 0
        for key in present:
            k = sum(1 for r in items if kind(r) == key)
            if k:
                ax.barh(row, k, left=left, height=0.55, color=colors[key][1], edgecolor=SURFACE, linewidth=2)
                ax.text(left + k / 2, row, str(k), ha="center", va="center", fontsize=10,
                        color="#0b0b0b" if key == "recovered" else INK)
            left += k
        valid = [r for r in items if r["e2_result"] != "excluded"]
        ok = sum(1 for r in valid if r["e2_result"] == "success")
        first = sum(1 for r in valid if kind(r) == "first_try")
        ax.text(left + 0.15, row, f"성공 {ok}/{len(valid)} · 첫 시도 {first}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(keys)), [f"{t} (LLM {l or '?'})" for t, l in reversed(keys)])
    ax.set_xlabel("시행 수")
    most = max(len([r for r in rows if (r["task"], r.get("llm", "")) == key]) for key in keys)
    ax.set_xlim(0, most * 1.35)  # 오른쪽에 성공 수 글자 자리
    ax.set_xticks(range(0, most + 1, max(1, most // 6)))
    ax.set_title("E2 과제 성공 (실제 로봇, 결제한 주문이 손님이 말한 주문과 같으면 성공)", loc="left", pad=28)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[key][1]) for key in present]
    ax.legend(handles, [colors[key][0] for key in present], ncol=len(present), frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=10)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- G1: 시연마다 모션·반응 지표 ---------------------------------------------------------------------------
def _num(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text or "")
    return float(m.group(1)) if m else None


def motion_series() -> list[dict]:
    sys.path.insert(0, str(ROOT / "tools"))
    import motion_audit as ma

    out = []
    for d in sorted(glob.glob(str(ROOT / "logs" / "2026*"))):
        p = Path(d)
        if not (p / "motion_cmd.csv").exists():
            continue
        r = ma.audit(p)
        if r["span_s"] < 90 or r["sessions"] == 0:
            continue
        m = {c["key"]: c["result"] for c in r["checks"]}
        # 표본이 작거나 믿기 어려운 값은 뺀다: 끄덕임 3번 이하, 예전 기록(audio.stats 없음)에서 계산한 50% 넘는 유실
        nods = re.search(r"(\d+)/(\d+) 통과", m.get("gesture_visible", ""))
        nod = _num(r"중앙값 ([\d.]+)°", m.get("gesture_visible", "")) if nods and int(nods.group(2)) >= 4 else None
        mic = _num(r"\(([\d.]+)%\)", m.get("mic_audio", ""))
        has_stats = '"audio.stats"' in (p / "events.jsonl").read_text(encoding="utf-8")
        if mic is not None and mic > 50 and not has_stats:
            mic = None
        out.append({"run": p.name, "label": f"{p.name[6:8]}일 {p.name[9:11]}:{p.name[11:13]}",
                    "nod": nod,
                    "rock": _num(r"1분에 ([\d.]+)번", m.get("posture", "")),
                    "hunt": _num(r"10 s당 ([\d.]+)번", m.get("still_hunting", "")),
                    "resp": _num(r"규칙 \d+번 중앙값 [\d.]+ s·90% ([\d.]+) s", m.get("response", "")),
                    "mic": mic})
    return out


def g1_motion(series: list[dict], path: Path) -> None:
    panels = [("nod", "끄덕임 실제 크기 (중앙값, °)", 6.0, "높을수록 좋음 · 기준 6°"),
              ("rock", "자세 바꿀 때 고개 흔들 (1분에)", 1.0, "낮을수록 좋음 · 기준 1번"),
              ("resp", "반응 시간 90% (규칙, s)", 1.0, "낮을수록 좋음 · 기준 1.0 s"),
              ("mic", "마이크 소리 유실 (%)", 1.0, "낮을수록 좋음 · 기준 1% (Wi-Fi)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for ax, (key, title, ref, note) in zip(axes.flat, panels):
        pts = [(i, s[key]) for i, s in enumerate(series) if s[key] is not None]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=SERIES["R"], linewidth=2, marker="o", markersize=5)
        ax.axhline(ref, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_title(title, loc="left", fontsize=12)
        ax.text(1.0, 1.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK2)
        ax.set_xticks(range(len(series)), [s["label"] for s in series], rotation=60, ha="right", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("실제 로봇 시연마다 자동 검수 지표 (11/29–11/30)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", type=Path, help="E1 요약 JSON (없으면 가장 최근 것)")
    ap.add_argument("--no-motion", action="store_true")
    ap.add_argument("--e2", type=Path, help="E2 세션 CSV (analyze_logs.py --goals) → fig_e2_tasks.png")
    ap.add_argument("--before", type=Path, help="고치기 전 E1 요약 JSON (같은 문장 세트) → fig_g5_before_after.png")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    if args.e2 is not None:
        e2_tasks(args.e2, OUT / "fig_e2_tasks.png")
        made.append("fig_e2_tasks.png")
    summary_path = args.e1 or (None if args.e2 is not None else
                               max(OUT.glob("e1_*_summary.json"), default=None, key=lambda p: p.stat().st_mtime))
    if summary_path is not None:
        summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        csv_path = Path(str(summary_path).replace("_summary.json", ".csv"))
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig"))) if csv_path.exists() else []
        g2_outcomes(summary, OUT / "fig_g2_outcomes.png")
        g3_categories(summary, OUT / "fig_g3_categories.png")
        made += ["fig_g2_outcomes.png", "fig_g3_categories.png"]
        if rows:
            g4_latency(rows, OUT / "fig_g4_latency.png")
            made.append("fig_g4_latency.png")
    if args.before is not None and summary_path is not None:
        g5_before_after(json.loads(args.before.read_text(encoding="utf-8")), summary, OUT / "fig_g5_before_after.png")
        made.append("fig_g5_before_after.png")
    if not args.no_motion:
        series = motion_series()
        (OUT / "g1_motion_series.json").write_text(json.dumps(series, ensure_ascii=False, indent=1), encoding="utf-8")
        g1_motion(series, OUT / "fig_g1_motion.png")
        made.append("fig_g1_motion.png")
    print("→ " + ", ".join(str((OUT / m).relative_to(ROOT)) for m in made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
