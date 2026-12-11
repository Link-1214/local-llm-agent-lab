"""
Local LLM Lab - 발표 슬라이드 만들기 (D-011)

역할:
- 상급자에게 실습을 설명할 16:9 HTML 슬라이드 한 파일(slides/deck.html)을 만든다.
- 인터넷 없이 열린다. 웹 글꼴·CDN·외부 스크립트를 쓰지 않고, 글꼴은 Windows 기본(맑은 고딕, Bahnschrift)만 쓴다.
- 숫자는 만들 때마다 측정 기록에서 다시 읽는다. 회사 노트북에서 다시 잰 뒤 이 스크립트만 다시 돌리면 숫자가 바뀐다.

읽는 것:
- runs/bench_*.json (가장 최근): 모델별 속도
- runs/<실행 폴더> (맨 위 단계만): 단독 측정 18칸. 채점은 build_overview·scoreboard와 같은 함수를 쓴다.
- runs/*_voc_*/result.json (있으면): VOC 분류·하이브리드 라우터 결과. 없으면 "진행 중" 화면을 낸다.
- runtime/models/*.gguf, dist/*-core.zip (있으면): 반입 패키지 크기
- guide/README.md: 따라하기 소요 시간 한 줄

중요 정책:
- 숫자를 지어내지 않는다. 파일에서 읽은 값은 출처를 슬라이드 아래에 적고, 판단·추정은 [추정]으로 표시한다.
- 측정 장비 이름은 `--machine`으로 받는다. 기본값은 이 PC CPU이며, 회사 노트북에서 다시 만들 때 바꿔 준다.

주의:
- tools/build_overview.py의 데이터 읽기·도식·한계 장면을 불러 쓴다. 그 파일은 고치지 않는다.
- deck.html은 runs/ 결과 페이지로 가는 링크를 담으므로 git에서 뺀다(slides/.gitignore).

쓰는 법:
- `python tools/build_slides.py` → slides/deck.html
- 회사 노트북에서: `python tools/build_slides.py --machine "회사 노트북 CPU (i7-1365U)"`
- 발표: ←/→·Space로 이동, Home/End, N으로 발표자 노트, 인쇄(Ctrl+P)는 한 장에 한 슬라이드
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import build_overview as overview  # noqa: E402

RUNS_DIR = overview.RUNS_DIR
OUT_PATH = PROJECT_ROOT / "slides" / "deck.html"
MODEL_DIR = PROJECT_ROOT / "runtime" / "models"
DIST_DIR = PROJECT_ROOT / "dist"
GUIDE_PATH = PROJECT_ROOT / "guide" / "README.md"
DEFAULT_MACHINE = "이 PC CPU (Ryzen 7 5800X 데스크톱, GPU 미사용)"
BENCH_THREADS = 4
DATASET_SHORT = {"easy_sales": "쉬움", "cs_tickets": "보통", "hard_orders": "어려움"}
DATASET_TOPIC = {"easy_sales": "카페 판매", "cs_tickets": "CS 상담 티켓", "hard_orders": "주문, 표 3개"}
VOC_ROUTES = (("local-2B", "전부 2B"), ("local-4B", "전부 4B"), ("cascade", "2B → 4B → 클라우드"))


@dataclass(frozen=True)
class Slide:
    """One 16:9 slide with its footer source line and presenter notes."""

    section: str
    body: str
    notes: str
    source: str = ""
    variant: str = ""


def main() -> int:
    """Build slides/deck.html from fixed explanations and the latest measurement files."""
    parser = argparse.ArgumentParser(description="발표 슬라이드(slides/deck.html)를 만듭니다.")
    parser.add_argument("--machine", default=DEFAULT_MACHINE, help="측정한 장비 이름(슬라이드에 그대로 표시)")
    arguments = parser.parse_args()

    solo_rows = overview._solo_rows()
    context = _Context(
        machine=arguments.machine,
        bench=overview._latest_bench(),
        bench_name=_latest_bench_name(),
        rows=solo_rows,
        stats=_matrix_stats(solo_rows),
        commit=overview._git_commit(),
        test_count=overview._test_count(),
        built_at=time.strftime("%Y-%m-%d %H:%M"),
    )
    slides = _slides(context)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(_document(slides, context), encoding="utf-8")
    voc = "있음" if _voc_rows() else "없음(진행 중 화면)"
    print(f"슬라이드: {OUT_PATH} ({len(slides)}장, 단독 측정 {context.stats['measured']}/{context.stats['total']}칸, VOC 결과 {voc})")
    return 0


# ---------- 데이터 읽기 ----------


@dataclass(frozen=True)
class _Context:
    machine: str
    bench: list[dict[str, Any]]
    bench_name: str
    rows: dict[tuple[str, str, str], dict[str, Any] | None]
    stats: dict[str, Any]
    commit: str
    test_count: int
    built_at: str


def _latest_bench_name() -> str:
    paths = sorted(RUNS_DIR.glob("bench_*.json"))
    return f"runs/{paths[-1].name}" if paths else "runs/bench_*.json 없음"


def _bench_record(bench: list[dict[str, Any]], model: str) -> dict[str, Any] | None:
    """Return the bench record for a model, preferring the thread count used for the scoreboard."""
    records = [record for record in bench if model in str(record.get("model", "")) and "roles" in record]
    preferred = [record for record in records if str(record.get("threads")) == str(BENCH_THREADS)]
    return (preferred or records or [None])[0]


def _matrix_stats(rows: dict[tuple[str, str, str], dict[str, Any] | None]) -> dict[str, Any]:
    """Return the headline numbers of the solo scoreboard, computed from scored runs."""
    present = {key: row for key, row in rows.items() if row}
    finished = [row for row in present.values() if row.get("score") and "error" not in row["score"]]
    stats: dict[str, Any] = {"measured": len(present), "total": len(rows), "finished": len(finished)}
    run_names = sorted(row["run"] for row in present.values())
    stats["window"] = _run_window(run_names)
    for model in overview.MODELS:
        seconds = [row["seconds"] for (app, dataset, row_model), row in present.items() if row_model == model]
        stats[f"seconds_{model}"] = (min(seconds), max(seconds)) if seconds else None
        stats[f"roles_simple_{model}"] = _sum_pair(present, "dashboard", model, ("easy_sales", "cs_tickets"), "role_correct", "role_total")
        stats[f"roles_hard_{model}"] = _sum_pair(present, "dashboard", model, ("hard_orders",), "role_correct", "role_total")
        stats[f"found_{model}"] = _sum_pair(present, "analyst", model, overview.DATASETS, "events_found", "events_total")
        stats[f"revealed_{model}"] = _sum_pair(present, "dashboard", model, overview.DATASETS, "events_revealed", "events_total")
        stats[f"loops_{model}"] = _sum_value(present, "analyst", model, "loop_attempts")
        stats[f"false_{model}"] = _sum_value(present, "analyst", model, "false_findings")
    ratios = []
    for app in overview.APPS:
        for dataset in overview.DATASETS:
            small, large = present.get((app, dataset, "2B")), present.get((app, dataset, "4B"))
            if small and large and small["seconds"]:
                ratios.append(large["seconds"] / small["seconds"])
    stats["ratio"] = (min(ratios), max(ratios)) if ratios else None
    forecasts = []
    for dataset in overview.DATASETS:
        for model in overview.MODELS:
            row = present.get(("forecast", dataset, model))
            if not row:
                continue
            score = row["score"] or {}
            forecasts.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "method_label": str((score.get("method") or {}).get("label", "")).split("(")[0],
                    "method": (score.get("method") or {}).get("mape"),
                    "direct": (score.get("llm_direct") or {}).get("mape"),
                    "naive": (score.get("seasonal_naive") or {}).get("mape"),
                }
            )
    stats["forecasts"] = forecasts
    comparable = [item for item in forecasts if _is_number(item["direct"]) and _is_number(item["naive"])]
    stats["direct_worse"] = (sum(1 for item in comparable if item["direct"] > item["naive"]), len(comparable))
    stats["direct_max"] = max(comparable, key=lambda item: item["direct"]) if comparable else None
    naives = [item["naive"] for item in comparable]
    stats["naive_range"] = (min(naives), max(naives)) if naives else None
    return stats


def _run_window(run_names: list[str]) -> str:
    stamps = [name[:13] for name in run_names if re.match(r"\d{8}_\d{4}", name)]
    if not stamps:
        return "측정 전"
    first, last = stamps[0], stamps[-1]
    day = f"{first[:4]}-{first[4:6]}-{first[6:8]}"
    return f"{day} {first[9:11]}:{first[11:13]}~{last[9:11]}:{last[11:13]}"


def _sum_pair(
    present: dict[tuple[str, str, str], dict[str, Any]],
    app: str,
    model: str,
    datasets: tuple[str, ...],
    hit_key: str,
    total_key: str,
) -> tuple[int, int] | None:
    hits, totals, seen = 0, 0, False
    for dataset in datasets:
        row = present.get((app, dataset, model))
        score = (row or {}).get("score") or {}
        if _is_number(score.get(hit_key)) and _is_number(score.get(total_key)):
            hits += int(score[hit_key])
            totals += int(score[total_key])
            seen = True
    return (hits, totals) if seen else None


def _sum_value(present: dict[tuple[str, str, str], dict[str, Any]], app: str, model: str, key: str) -> int | None:
    values = [
        int(row["score"][key])
        for (row_app, _dataset, row_model), row in present.items()
        if row_app == app and row_model == model and _is_number((row.get("score") or {}).get(key))
    ]
    return sum(values) if values else None


def _hidden_events(rows: dict[tuple[str, str, str], dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Return every planted event with whether each app and model surfaced it."""
    events: list[dict[str, Any]] = []
    for dataset in overview.DATASETS:
        by_id: dict[str, dict[str, Any]] = {}
        for app in ("dashboard", "analyst"):
            for model in overview.MODELS:
                row = rows.get((app, dataset, model))
                for event in ((row or {}).get("score") or {}).get("events", []) or []:
                    entry = by_id.setdefault(event.get("id", ""), {"dataset": dataset, "title": event.get("title", ""), "marks": {}})
                    if app == "dashboard":
                        mark = "yes" if event.get("revealed") else "date" if event.get("date_only") else "no"
                    else:
                        mark = "yes" if event.get("found") else "no"
                    entry["marks"][(app, model)] = mark
        events.extend(by_id[event_id] for event_id in sorted(by_id))
    return events


def _voc_rows() -> list[dict[str, Any]]:
    """Return the scored newest VOC run for each route, in VOC_ROUTES order."""
    try:
        from llm_lab.apps.voc.score import score_run
    except ImportError:
        return []
    newest: dict[str, Path] = {}
    for run_dir in sorted(RUNS_DIR.glob("2026*_voc_*")):
        try:
            result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(result, dict) and result.get("route"):
            newest[str(result["route"])] = run_dir
    rows = []
    for route, label in VOC_ROUTES:
        run_dir = newest.get(route)
        if run_dir is None:
            continue
        try:
            score = score_run(run_dir, PROJECT_ROOT / "data" / "voc_tickets")
        except (OSError, ValueError, KeyError) as error:
            score = {"error": type(error).__name__}
        rows.append({"label": label, "run": run_dir.name, "score": score})
    return rows


def _percent(value: Any) -> str:
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "-"


def _scenes() -> list[dict[str, str]]:
    """Return the failure scenes written in build_overview, parsed from its section HTML."""
    pattern = re.compile(
        r'<div class="scene"><div class="scene-tag">(.*?)</div><h3>(.*?)</h3><p>(.*?)</p><a href="(.*?)">', re.S
    )
    return [
        {"tag": tag, "title": title, "text": text, "path": path.replace("../", "", 1)}
        for tag, title, text, path in pattern.findall(overview._section_failures())
    ]


def _guide_duration() -> str:
    try:
        text = GUIDE_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(r"^> 소요:\s*(.+)$", text, re.M)
    return match.group(1).strip() if match else ""


def _package_sizes() -> list[tuple[str, str, str]]:
    """Return (file, size, note) rows for the release package, measured from files when present."""
    rows: list[tuple[str, str, str]] = []
    core_zips = sorted(DIST_DIR.glob("**/*-core.zip")) if DIST_DIR.exists() else []
    if core_zips:
        rows.append((core_zips[-1].name, _gigabytes(core_zips[-1].stat().st_size), "코드, 문서, 내장 Python, llama.cpp CPU판 [실측: dist/]"))
    else:
        rows.append(("local-llm-lab-<버전>-core.zip", "약 36MB", "코드, 문서, 내장 Python, llama.cpp CPU판 (시험 패키지 기준)"))
    for path in sorted(MODEL_DIR.glob("*.gguf")) if MODEL_DIR.exists() else []:
        split_note = "GitHub 파일당 2GiB 제한으로 두 조각으로 나눠 올림" if path.stat().st_size > 1_900 * 1024 * 1024 else "한 파일"
        rows.append((path.name, _gigabytes(path.stat().st_size), split_note))
    return rows


def _gigabytes(size_bytes: int) -> str:
    if size_bytes < 1_000_000_000:
        return f"{size_bytes / 1_000_000:.0f}MB"
    return f"{size_bytes / 1_000_000_000:.1f}GB"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------- 숫자 표기 ----------


def _range_text(pair: tuple[float, float] | None, unit: str = "초", digits: int = 0) -> str:
    if not pair:
        return "측정 전"
    low, high = pair
    return f"{low:.{digits}f}~{high:.{digits}f}{unit}"


def _pair_text(pair: tuple[int, int] | None) -> str:
    return f"{pair[0]}/{pair[1]}" if pair else "측정 전"


def _both_models(stats: dict[str, Any], key: str) -> str:
    """Return '2/8' when both models agree, otherwise '2B 3/8, 4B 1/8'."""
    small, large = stats.get(f"{key}_2B"), stats.get(f"{key}_4B")
    if small and large and small == large:
        return _pair_text(small)
    return f"2B {_pair_text(small)}, 4B {_pair_text(large)}"


# ---------- 슬라이드 ----------


def _slides(context: _Context) -> list[Slide]:
    return [
        _slide_title(context),
        _slide_why(),
        _slide_local_llm(context),
        _slide_speed(context),
        _slide_agent(),
        _slide_design(),
        _slide_built(context),
        _slide_hidden_events(context),
        _slide_demo(context),
        _slide_matrix(context),
        _slide_conclusions(context),
        _slide_event_matrix(context),
        _slide_forecast(context),
        _slide_scenes(),
        _slide_cost(context),
        _slide_router(),
        _slide_next(context),
        _slide_package(),
    ]


def _slide_title(context: _Context) -> Slide:
    stats = context.stats
    body = f"""
<div class="cover">
  <p class="cover-kicker">로컬 LLM 에이전트 실습 보고</p>
  <h1>노트북 안의 작은 AI는<br>어디까지 일할 수 있나</h1>
  <p class="cover-lead">GPU 없는 업무 노트북을 가정하고, 로컬 LLM으로 도는 앱 {len(overview.APPS)}개를 만들어 {stats['total']}가지 조합(앱 × 데이터 난이도 × 모델 크기)을 직접 재 봤습니다.</p>
  <dl class="cover-facts">
    <div><dt>측정한 조합</dt><dd>{stats['measured']}<span>칸</span></dd></div>
    <div><dt>끝까지 돈 조합</dt><dd>{stats['finished']}<span>/{stats['measured']}</span></dd></div>
    <div><dt>측정 장비</dt><dd class="cover-machine">{overview._e(context.machine)}</dd></div>
  </dl>
</div>"""
    notes = (
        "<p>오늘은 '회사 AI 비용 일부를 노트북 안의 작은 AI로 옮길 수 있나'를 실제로 만들어 보고 잰 결과를 말씀드립니다.</p>"
        "<p>숫자는 모두 측정 기록 파일에서 읽어 이 슬라이드를 만들었습니다. 지금 숫자는 회사 노트북이 아니라 집 PC의 CPU로 잰 값이고, 각 조합은 1번씩 돌렸습니다.</p>"
        "<p>조작: →/Space 다음, ← 이전, N 발표자 노트.</p>"
    )
    return Slide("시작", body, notes, f"생성 {context.built_at}, 기준 커밋 {context.commit}, 측정 {stats['window']}", "is-cover")


def _slide_why() -> Slide:
    body = """
<h2>회사가 AI에 쓰는 비용, 일부는 노트북 안으로 옮길 수 있을까</h2>
<p class="lead">결론을 미리 정하지 않고, 직접 만들어 보고 숫자로 답하기로 했습니다.</p>
<ol class="questions">
  <li><b>돌아가나</b><span>인터넷 없이, GPU 없는 노트북에서 끝까지 결과를 내는가. 얼마나 기다려야 하는가.</span></li>
  <li><b>맞히나</b><span>정답을 미리 숨겨 둔 데이터로 채점해, 얼마나 맞히고 얼마나 틀리는가.</span></li>
  <li><b>무엇을 옮길까</b><span>어떤 종류의 일은 로컬로 충분하고, 어떤 일은 클라우드 AI가 필요한가.</span></li>
</ol>"""
    notes = (
        "<p>출발점은 비용 질문입니다. Claude 같은 클라우드 AI는 쓸 때마다 돈이 듭니다. 노트북 안에서 도는 작은 모델은 사용료가 없고 데이터가 밖으로 나가지 않지만, 작고 느립니다.</p>"
        "<p>그래서 세 가지를 확인했습니다. 돌아가는지, 맞히는지, 그리고 그래서 어떤 일을 옮기면 되는지.</p>"
    )
    return Slide("배경", body, notes, "docs/tasks/2026-12-10_kickoff.md 1장, docs/DECISIONS.md D-005")


def _slide_local_llm(context: _Context) -> Slide:
    model_sizes = {path.name.split("-Q")[0]: _gigabytes(path.stat().st_size) for path in MODEL_DIR.glob("*.gguf")} if MODEL_DIR.exists() else {}
    size_text = ", ".join(f"{name.replace('Qwen3.5-', '')} {size}" for name, size in sorted(model_sizes.items())) or "모델 파일 없음"
    body = f"""
<h2>로컬 LLM: 인터넷 대신 내 노트북 안에서 도는 작은 AI</h2>
<div class="cols cols-55">
  <div class="plain">
    <p>Claude 같은 서비스는 회사 밖의 큰 서버에서 돕니다. 로컬 LLM은 같은 종류의 언어 모델을 <b>작게 줄여 내 PC에서</b> 돌립니다.</p>
    <ul class="pros-cons">
      <li class="pro">사용료가 없고, 데이터가 밖으로 나가지 않습니다.</li>
      <li class="pro">인터넷과 설치 권한 없이 압축만 풀면 돕니다.</li>
      <li class="con">대신 작고 느립니다. 이번 실습은 그 차이를 재는 일입니다.</li>
    </ul>
    <p class="small">쓴 모델: Qwen3.5 2B, 4B (Apache-2.0). B는 매개변수 10억 개 단위로, 클수록 똑똑하고 느립니다. 파일 크기 {overview._e(size_text)}.</p>
  </div>
  <div class="spec">
    <div class="spec-card is-target">
      <p class="spec-name">실습 대상: 회사 업무 노트북</p>
      <dl><dt>CPU</dt><dd>Intel i7-1365U (저전력)</dd><dt>메모리</dt><dd>32GB</dd><dt>그래픽</dt><dd>내장 그래픽뿐, 사실상 CPU로 실행</dd></dl>
    </div>
    <div class="spec-card">
      <p class="spec-name">오늘 숫자를 잰 장비</p>
      <dl><dt>장비</dt><dd>{overview._e(context.machine)}</dd><dt>엔진</dt><dd>llama.cpp CPU판, 설치 없음</dd></dl>
      <p class="spec-warn">회사 노트북 값이 아닙니다. 노트북에서 다시 재면 이 자료가 새 숫자로 바뀝니다.</p>
    </div>
  </div>
</div>"""
    notes = (
        "<p>로컬 LLM은 '내 PC 안에서 도는 작은 ChatGPT'라고 보시면 됩니다.</p>"
        "<p>오른쪽이 중요합니다. 실습 대상은 GPU 없는 업무 노트북이지만, 오늘 숫자는 제 PC에서 GPU를 끄고 CPU로만 잰 값입니다. 노트북은 입력을 읽는 속도가 이보다 2~3배 느릴 것으로 봅니다(추정).</p>"
    )
    return Slide("원리", body, notes, "docs/tasks/2026-12-10_kickoff.md 2장, docs/measurements/00_speed.md, runtime/models 파일 크기")


def _slide_speed(context: _Context) -> Slide:
    records = {model: _bench_record(context.bench, model) for model in overview.MODELS}
    if not any(records.values()):
        body = "<h2>토큰과 속도</h2><p class='lead'>속도 측정 기록이 없습니다. 메뉴 7번으로 잰 뒤 다시 만들어 주세요.</p>"
        return Slide("원리", body, "<p>속도 기록 없음.</p>", context.bench_name)
    bars = []
    largest = 0.0
    parts: dict[str, tuple[float, float]] = {}
    for model, record in records.items():
        if not record:
            continue
        roles = record["roles"]
        read_seconds = roles["prompt_tokens"] / roles["prompt_per_second"] if roles.get("prompt_per_second") else 0.0
        write_seconds = roles["predicted_tokens"] / roles["predicted_per_second"] if roles.get("predicted_per_second") else 0.0
        parts[model] = (read_seconds, write_seconds)
        largest = max(largest, read_seconds + write_seconds)
    for model, (read_seconds, write_seconds) in parts.items():
        record = records[model] or {}
        read_width = read_seconds / largest * 100
        write_width = write_seconds / largest * 100
        bars.append(
            f'<div class="speed-row"><div class="speed-model">{model}<small>{record["short"]["predicted_per_second"]:.0f} 토큰/초</small></div>'
            f'<div class="speed-bar"><div class="speed-track"><span class="seg-read" style="width:{read_width:.1f}%"></span>'
            f'<span class="seg-write" style="width:{write_width:.1f}%"></span></div>'
            f'<p class="speed-label"><b class="label-read">입력 읽기 {read_seconds:.0f}초</b> + <b class="label-write">답 쓰기 {write_seconds:.0f}초</b> = 약 {read_seconds + write_seconds:.0f}초</p></div></div>'
        )
    large = parts.get("4B") or next(iter(parts.values()))
    large_record = records.get("4B") or next(record for record in records.values() if record)
    write_share = large[1] / (large[0] + large[1]) * 100
    body = f"""
<h2>시간 대부분은 AI가 답을 '쓰는' 데 듭니다</h2>
<p class="lead">AI는 글을 토큰(대략 한글 1~2글자) 단위로 읽고 씁니다. CPU에서는 쓰기가 읽기보다 훨씬 느립니다.</p>
<div class="speed">
  <p class="speed-caption">열 역할 판단 1회: 입력 {large_record['roles']['prompt_tokens']}토큰을 읽고 답 약 {large_record['roles']['predicted_tokens']}토큰을 씀 (스레드 {large_record['threads']}개)</p>
  {''.join(bars)}
</div>
<div class="takeaway"><span class="num">{write_share:.0f}%</span><p>4B가 이 판단에 쓴 시간 중 답을 쓰는 비중입니다. 그래서 <b>AI에게 짧게 쓰게 하는 것</b>이 가장 큰 속도 대책이었습니다. 이유 설명 칸을 빼고, 답을 한 줄로 받습니다.</p></div>"""
    notes = (
        f"<p>막대는 같은 질문 하나(표의 각 열이 날짜인지, 금액인지 등)를 처리한 시간입니다. 읽기와 쓰기 시간은 기록의 토큰 수와 속도로 계산했습니다.</p>"
        f"<p>2B는 초당 약 {records['2B']['short']['predicted_per_second'] if records.get('2B') else '-'}토큰, 4B는 약 {records['4B']['short']['predicted_per_second'] if records.get('4B') else '-'}토큰을 씁니다. 사람이 읽는 속도와 비슷하지만, 에이전트는 한 작업에 이런 질문을 여러 번 합니다.</p>"
        "<p>노트북에서는 읽기 쪽이 더 느려질 것으로 봅니다(추정).</p>"
    )
    return Slide("원리", body, notes, f"[실측] {context.bench_name}, {context.machine}")


def _slide_agent() -> Slide:
    body = f"""
<h2>에이전트: 스스로 고르고, 실행하고, 보고, 다시 고르는 프로그램</h2>
<p class="lead">챗봇은 한 번 답하고 끝납니다. 에이전트는 목표를 이룰 때까지 이 반복을 돕니다. 분석 리포트 앱이 이렇게 움직입니다.</p>
<div class="diagram-wrap">{overview._LOOP_SVG}</div>
<p class="legend"><span class="key key-llm"></span>로컬 LLM이 판단하는 단계 <span class="key key-code"></span>코드가 검사하고 실행하는 단계 <span class="key key-out"></span>끝내기</p>"""
    notes = (
        "<p>왼쪽부터: AI가 '다음엔 채널별 일별 건수를 보자'고 고르면, 코드가 그 요청이 말이 되는지 검사하고 실제 집계를 돌려 결과를 돌려줍니다. AI는 결과를 읽고 메모한 뒤 다음 행동을 고릅니다.</p>"
        "<p>빨간 점선이 핵심입니다. 틀린 요청이면 코드가 '이 열은 없습니다'처럼 문제 목록을 돌려주며 최대 3번 다시 시킵니다.</p>"
    )
    return Slide("원리", body, notes, "llm_lab/apps/analyst, docs/overview.html 개념 설명")


def _slide_design() -> Slide:
    body = """
<h2>핵심 설계: AI는 판단만, 일은 코드가 합니다</h2>
<p class="lead">작은 모델은 계산을 틀리고, 형식을 깨고, 없는 이름을 지어냅니다. 그래서 역할을 나눴습니다.</p>
<div class="cols cols-even split">
  <div class="role role-llm"><h3>로컬 LLM이 하는 일</h3><ul>
    <li>각 열이 날짜·금액·분류 중 무엇인지 고르기</li>
    <li>다음에 볼 집계, 쓸 예측 방법 고르기</li>
    <li>코드가 준 숫자만 써서 해설 쓰기</li></ul></div>
  <div class="role role-code"><h3>코드가 하는 일</h3><ul>
    <li>계산, 집계, 차트와 HTML 그리기</li>
    <li>AI 답의 형식과 내용 검사</li>
    <li>정답지와 대조해 채점</li></ul></div>
</div>
<p class="section-label flow-label">형식 강제와 되묻기</p>
<ol class="flow">
  <li>정해진 형식(JSON)으로만 답하게 강제</li>
  <li>코드가 검사해 틀린 곳을 목록으로 돌려줌</li>
  <li>최대 3번 고치게 함</li>
  <li>그래도 안 되면 코드 기본값으로 대신하고 화면에 표시</li>
</ol>"""
    notes = (
        "<p>이 분담 덕분에 2B 같은 아주 작은 모델로도 모든 앱이 끝까지 결과를 냈습니다.</p>"
        "<p>아래 네 단계가 '형식 강제와 되묻기'입니다. 실패를 숨기지 않는 것이 중요합니다. AI가 끝내 못 고치면 코드가 기본값으로 채우고, 그 사실을 결과 화면과 기록에 남깁니다.</p>"
    )
    return Slide("원리", body, notes, "docs/DECISIONS.md D-004, D-010")


def _slide_built(context: _Context) -> Slide:
    body = f"""
<h2>만든 것: 문제를 내는 공장, 푸는 앱 3개, 채점표</h2>
<div class="diagram-wrap is-wide">{overview._ARCH_SVG}</div>
<ul class="inline-facts">
  <li><b>데이터 공장</b> 설계도 한 장으로 수만 행의 가짜 데이터와 정답지를 만듭니다.</li>
  <li><b>앱 3개</b> 대시보드, 분석 리포트, 14일 예측. 모두 같은 공통 엔진을 씁니다.</li>
  <li><b>자동 시험 {context.test_count}개</b> Python 기본 기능만 써서 설치할 것이 없습니다.</li>
</ul>"""
    notes = (
        "<p>왼쪽 데이터 공장이 문제를 냅니다. 가짜 데이터(입력)와 정답지를 따로 둡니다. 가운데 앱들은 입력 CSV만 보고 풀고, 오른쪽 채점표가 끝난 뒤에야 정답지와 대조합니다.</p>"
        "<p>모두 Python 표준 기능만 써서 회사 PC에 따로 설치할 것이 없습니다.</p>"
    )
    return Slide("만든 것", body, notes, "llm_lab/, tools/, tests/ (시험 개수는 tests/에서 셈)")


def _slide_hidden_events(context: _Context) -> Slide:
    events = _hidden_events(context.rows)
    grouped: dict[str, list[str]] = {}
    for event in events:
        grouped.setdefault(event["dataset"], []).append(event["title"])
    columns = "".join(
        f'<div class="event-set"><h3>{DATASET_SHORT.get(dataset, dataset)} <small>{overview._e(DATASET_TOPIC.get(dataset, ""))}</small></h3>'
        f'<ul>{"".join(f"<li>{overview._e(title)}</li>" for title in titles)}</ul></div>'
        for dataset, titles in grouped.items()
    )
    body = f"""
<h2>정답을 숨겨 두고 채점합니다</h2>
<ol class="steps">
  <li><b>심는다</b> 데이터 공장이 가짜 데이터를 만들며 '사건'을 일부러 넣고, 정답지에만 적습니다.</li>
  <li><b>푼다</b> 앱은 정답지를 보지 못하고 데이터만 봅니다.</li>
  <li><b>대조한다</b> 끝난 뒤 정답지와 비교해 몇 개를 찾았는지 셉니다.</li>
</ol>
<p class="section-label">이번에 숨긴 사건 {len(events)}개</p>
<div class="event-sets">{columns or '<p>정답지가 담긴 채점 결과가 아직 없습니다.</p>'}</div>"""
    notes = (
        "<p>회사 데이터는 쓰지 않았습니다. 모두 가짜 데이터라 정답을 우리가 정확히 압니다.</p>"
        "<p>예를 들어 '결제 시스템 장애로 결제 문의가 하루 4배'라는 사건을 심어 두면, 앱이 데이터만 보고 그 날과 원인을 짚어 내는지 봅니다. 쉬움 데이터 2개, 보통 3개, 어려움 3개입니다.</p>"
    )
    return Slide("만든 것", body, notes, "data/<세트>/answer/ 정답지, 채점 결과의 사건 목록")


def _slide_demo(context: _Context) -> Slide:
    def seconds(app: str, dataset: str, model: str) -> float | None:
        row = context.rows.get((app, dataset, model))
        return row["seconds"] if row else None

    def link(app: str, dataset: str, model: str) -> str:
        row = context.rows.get((app, dataset, model))
        if not row or not row["page"].exists():
            return ""
        relative = (Path("..") / row["page"].relative_to(PROJECT_ROOT)).as_posix()
        return f' <a href="{overview._e(relative)}">미리 돌린 결과 열기</a>'

    steps = [
        ("1", "데이터 만들기 (보통)", "가짜 데이터와 정답지가 따로 생기는 것", None, "몇 초, AI 안 씀"),
        ("4", "대시보드, 보통 데이터, 2B", "AI가 열 역할을 고르고 차트를 설계, 튀는 날 빨간 점", seconds("dashboard", "cs_tickets", "2B"), link("dashboard", "cs_tickets", "2B")),
        ("6", "예측, 쉬움 데이터, 2B", "AI가 숫자를 직접 쓴 예측이 크게 빗나가는 장면", seconds("forecast", "easy_sales", "2B"), link("forecast", "easy_sales", "2B")),
        ("5", "분석 리포트, 보통 데이터, 4B", "스스로 집계를 골라 가며 조사. 길어서 결과만 엽니다", None, link("analyst", "cs_tickets", "4B")),
        ("8", "채점표", "정답지와 대조한 한 장", None, "몇 초"),
    ]
    live_seconds = sum(value for _number, _label, _show, value, _extra in steps if value)
    analyst_seconds = seconds("analyst", "cs_tickets", "4B")
    rows_html = "".join(
        f"<tr><td class='menu-no'>{number}</td><td><b>{overview._e(label)}</b><br><span class='muted'>{overview._e(show)}</span></td>"
        f"<td class='time'>{f'{value:.0f}초' if value else ''}{extra}</td></tr>"
        for number, label, show, value, extra in steps
    )
    body = f"""
<h2>시연: start.bat 메뉴 번호 순서</h2>
<p class="lead">기다리는 시간 자체가 보여 줄 거리입니다. 길게 걸리는 분석은 미리 돌린 결과를 엽니다.</p>
<table class="demo"><thead><tr><th>메뉴</th><th>보여 줄 것</th><th>걸린 시간 [실측]</th></tr></thead><tbody>{rows_html}</tbody></table>
<p class="small">실시간 시연 합계 약 {live_seconds / 60:.0f}분(측정 장비 기준). 분석 리포트 4B는 {f'{analyst_seconds:.0f}초' if analyst_seconds else '측정 전'} 걸려 결과만 엽니다. 회사 노트북에서는 더 걸릴 수 있습니다.</p>"""
    notes = (
        "<p>start.bat을 더블클릭하면 번호 메뉴가 뜹니다. 1번으로 데이터를 만들고, 4번 대시보드를 2B로 돌립니다. 돌아가는 동안 화면에 찍히는 진행 상황을 보여 드립니다.</p>"
        "<p>6번 예측에서는 결과 화면의 오차 표를 짚어 주세요. 'AI가 직접 쓴 숫자' 줄이 크게 틀립니다.</p>"
        "<p>분석 리포트는 3분 넘게 걸려 표 안의 링크로 미리 돌린 결과를 엽니다. 마지막으로 8번 채점표.</p>"
    )
    return Slide("만든 것", body, notes, f"[실측] runs/ 단독 실행 기록, {context.machine}")


def _slide_matrix(context: _Context) -> Slide:
    body_rows = []
    for dataset in overview.DATASETS:
        for model in overview.MODELS:
            cells = []
            dash = context.rows.get(("dashboard", dataset, model))
            analyst = context.rows.get(("analyst", dataset, model))
            forecast = context.rows.get(("forecast", dataset, model))
            if dash:
                score = dash["score"] or {}
                date_only = score.get("events_date_only", 0)
                cells += [
                    f"<td>{dash['seconds']:.0f}초</td>",
                    f"<td>{score.get('role_correct')}/{score.get('role_total')}</td>",
                    f"<td>{score.get('events_revealed')}/{score.get('events_total')}{f'<small> 날짜만 {date_only}</small>' if date_only else ''}</td>",
                ]
            else:
                cells.append('<td colspan="3" class="pending">측정 전</td>')
            if analyst:
                score = analyst["score"] or {}
                cells += [
                    f"<td class='group-start'>{analyst['seconds']:.0f}초</td>",
                    f"<td><b>{score.get('events_found')}/{score.get('events_total')}</b></td>",
                    f"<td>{score.get('false_findings')}</td>",
                ]
            else:
                cells.append('<td colspan="3" class="pending group-start">측정 전</td>')
            if forecast:
                score = forecast["score"] or {}
                direct = (score.get("llm_direct") or {}).get("mape")
                naive = (score.get("seasonal_naive") or {}).get("mape")
                worse = _is_number(direct) and _is_number(naive) and direct > naive
                cells += [
                    f"<td class='group-start'>{forecast['seconds']:.0f}초</td>",
                    f"<td class='{'is-worse' if worse else ''}'>{direct}%</td>",
                    f"<td>{naive}%</td>",
                ]
            else:
                cells.append('<td colspan="3" class="pending group-start">측정 전</td>')
            first = model == overview.MODELS[0]
            label = f"<td rowspan='{len(overview.MODELS)}' class='dataset'>{DATASET_SHORT[dataset]}</td>" if first else ""
            body_rows.append(f"<tr class='{'row-first' if first else ''}'>{label}<td class='model'>{model}</td>{''.join(cells)}</tr>")
    body = f"""
<h2>측정표: 앱 3개 × 데이터 3종 × 모델 2개</h2>
<table class="matrix">
<thead>
<tr class="group-head"><th colspan="2"></th><th colspan="3">대시보드</th><th colspan="3" class="group-start">분석 리포트</th><th colspan="3" class="group-start">예측 (14일 오차, 작을수록 좋음)</th></tr>
<tr><th>데이터</th><th>모델</th><th>시간</th><th>열 역할 정답</th><th>사건 드러남</th><th class="group-start">시간</th><th>사건 찾음</th><th>헛발견</th><th class="group-start">시간</th><th>AI가 직접</th><th>지난주 복사</th></tr>
</thead>
<tbody>{''.join(body_rows)}</tbody></table>
<p class="caveat">[실측] {overview._e(context.machine)}, 앱마다 단독 실행, <b>각 칸 1회</b>. 같은 조건에서도 결과가 흔들리므로 한 칸보다 표 전체의 경향을 보세요. 붉은 칸은 AI가 직접 쓴 예측이 '지난주 값 복사'보다 나빴던 경우입니다.</p>"""
    notes = (
        "<p>18칸 전체 표입니다. 세로는 데이터 난이도와 모델, 가로는 앱입니다.</p>"
        "<p>읽는 법만 짚겠습니다. 대시보드의 '열 역할 정답'은 쉬움·보통에서 만점, 어려움에서 떨어집니다. 분석의 '사건 찾음'은 대부분 0~1개입니다. 예측은 붉은 칸이 많습니다.</p>"
        "<p>각 칸은 한 번씩 돌린 결과라 흔들립니다. 예를 들어 분석 4B 보통 데이터는 개발 중엔 3개 중 2개, 이번엔 1개였습니다.</p>"
    )
    return Slide("결과", body, notes, f"[실측] runs/ 단독 실행 {context.stats['measured']}칸 ({context.stats['window']}), tools/scoreboard.py 채점", "is-dense")


def _slide_conclusions(context: _Context) -> Slide:
    stats = context.stats
    found_small, found_large = stats.get("found_2B"), stats.get("found_4B")
    if found_small and found_large and found_large[0] > found_small[0]:
        found_note = "4B가 조금 더 찾았지만, 절반에 못 미칩니다."
    else:
        found_note = "큰 모델인 4B도 더 많이 찾지 못했습니다."
    loops_small, loops_large = stats.get("loops_2B"), stats.get("loops_4B")
    loop_note = f" 같은 집계 반복은 {loops_small}회에서 {loops_large}회로 줄었습니다." if loops_small is not None and loops_large is not None else ""
    ratio = stats.get("ratio")
    tiles = [
        (
            f"{stats['finished']}/{stats['measured']}",
            "끝까지 돈다",
            f"모든 조합이 결과를 냈습니다. 한 번에 2B {_range_text(stats.get('seconds_2B'))}, 4B {_range_text(stats.get('seconds_4B'))}.",
            "good",
        ),
        (
            _both_models(stats, "roles_simple"),
            "정해진 목록에서 고르기는 잘한다",
            f"쉬움·보통 데이터의 열 역할 정답. 어려운 데이터에서는 2B {_pair_text(stats.get('roles_hard_2B'))}, 4B {_pair_text(stats.get('roles_hard_4B'))}로 떨어졌습니다.",
            "good",
        ),
        (
            _both_models(stats, "found"),
            "스스로 찾아내기는 약하다",
            f"분석 에이전트가 찾은 숨긴 사건. {found_note}",
            "bad",
        ),
        (
            _range_text(ratio, "배", 1) if ratio else "측정 전",
            "큰 모델이 늘 낫지는 않다",
            f"4B가 2B 대비 걸린 시간(칸별).{loop_note} 찾은 사건 수는 위와 같습니다.",
            "neutral",
        ),
    ]
    tiles_html = "".join(
        f'<div class="tile tile-{tone}"><p class="num">{overview._e(value)}</p><h3>{overview._e(title)}</h3><p>{overview._e(text)}</p></div>'
        for value, title, text, tone in tiles
    )
    body = f"""
<h2>측정이 보여 준 네 가지</h2>
<div class="tiles">{tiles_html}</div>"""
    notes = (
        "<p>첫째, 작은 모델로도 끝까지 갑니다. 앞에서 본 '판단만 AI, 일은 코드' 구조 덕분입니다.</p>"
        "<p>둘째, 정해진 선택지에서 고르는 일은 잘합니다. 셋째, 여러 단계를 스스로 조사해 찾아내는 일은 약합니다.</p>"
        "<p>넷째, 4B가 2B보다 대체로 느렸지만 결과가 확실히 낫지는 않았습니다. 큰 모델로 바꾸는 것만으로 해결되지 않는다는 뜻입니다.</p>"
    )
    return Slide("결과", body, notes, f"[실측] 위 측정표에서 계산, 각 칸 1회, {context.machine}")


def _slide_event_matrix(context: _Context) -> Slide:
    events = _hidden_events(context.rows)
    columns = [("dashboard", "2B"), ("dashboard", "4B"), ("analyst", "2B"), ("analyst", "4B")]
    totals = {column: 0 for column in columns}
    rows_html = []
    for event in events:
        marks = []
        for column in columns:
            mark = event["marks"].get(column, "none")
            if mark == "yes":
                totals[column] += 1
            label = {"yes": "찾음", "date": "날짜만", "no": "못 찾음", "none": "측정 전"}[mark]
            marks.append(f'<td><span class="dot dot-{mark}" title="{label}"></span><span class="sr">{label}</span></td>')
        rows_html.append(
            f"<tr><td class='event-data'>{DATASET_SHORT.get(event['dataset'], '')}</td><td class='event-title'>{overview._e(event['title'])}</td>{''.join(marks)}</tr>"
        )
    total_cells = "".join(f"<td><b>{totals[column]}</b>/{len(events)}</td>" for column in columns)
    body = f"""
<h2>숨긴 사건 {len(events)}개, 무엇을 찾았나</h2>
<table class="events">
<thead><tr><th></th><th></th><th colspan="2">대시보드</th><th colspan="2">분석 리포트</th></tr>
<tr><th>데이터</th><th>사건</th><th>2B</th><th>4B</th><th>2B</th><th>4B</th></tr></thead>
<tbody>{''.join(rows_html)}<tr class="total"><td></td><td>합계</td>{total_cells}</tr></tbody></table>
<p class="legend"><span class="dot dot-yes"></span>찾음 <span class="dot dot-date"></span>날짜만 짚음 (대시보드) <span class="dot dot-no"></span>못 찾음</p>"""
    notes = (
        "<p>사건별로 누가 찾았는지 본 표입니다. 짧고 굵은 사건(하루 4배, 하루 누락)은 가끔 찾지만, 2주에 걸쳐 조금씩 달라진 사건은 거의 못 찾습니다.</p>"
        "<p>대시보드가 찾은 것도 대부분 코드가 기본으로 그린 '범주별 일별 선 차트'와 코드가 찍은 빨간 점 덕분이었습니다.</p>"
    )
    return Slide("결과", body, notes, "[실측] 채점 결과의 사건별 판정 (dashboard·analyst score.py), 각 칸 1회")


def _slide_forecast(context: _Context) -> Slide:
    forecasts = context.stats["forecasts"]
    if not forecasts:
        body = "<h2>숫자 예측은 AI에게 맡기면 안 됩니다</h2><p class='lead'>예측 측정 결과가 아직 없습니다.</p>"
        return Slide("결과", body, "<p>예측 결과 없음.</p>", "runs/")
    chart = _forecast_chart(forecasts)
    worse, comparable = context.stats["direct_worse"]
    peak = context.stats["direct_max"]
    naive_range = context.stats["naive_range"]
    peak_text = f"{peak['direct']:.0f}%" if peak else "-"
    body = f"""
<h2>숫자 예측은 AI에게 직접 맡기면 안 됩니다</h2>
<div class="cols cols-chart">
  <div class="chart-box">{chart}</div>
  <div class="side-facts">
    <p><span class="num num-limit">{peak_text}</span>AI가 숫자를 직접 쓴 예측의 최대 오차 ({DATASET_SHORT.get(peak['dataset'], '') if peak else ''} 데이터, {peak['model'] if peak else ''})</p>
    <p><span class="num">{worse}/{comparable}</span>AI 직접 예측이 '지난주 값 그대로 복사'보다 나빴던 조합</p>
    <p class="small">지난주 복사의 오차는 {_range_text(naive_range, '%', 1)}. 이 가짜 데이터는 요일 반복이 뚜렷해 단순한 방법이 이미 강합니다. 교훈은 'AI가 더 정교하다'가 아니라 '단순한 기준선부터 이겨야 한다'입니다.</p>
  </div>
</div>"""
    notes = (
        "<p>예측 앱은 AI가 예측 방법을 고르고 코드가 계산합니다. 비교용으로 AI에게 숫자를 직접 쓰게도 했습니다.</p>"
        "<p>붉은 막대가 AI가 직접 쓴 숫자의 오차입니다. 회색 '지난주 복사'는 지난주 같은 요일 값을 그대로 쓰는 가장 단순한 방법입니다. 대부분 붉은 막대가 더 깁니다.</p>"
        "<p>어려운 데이터에서는 AI 직접 예측이 비슷하거나 조금 나은 경우도 있었습니다. 지난주 값을 베낀 결과라 '잘 예측했다'로 보기는 어렵습니다.</p>"
    )
    return Slide("결과", body, notes, "[실측] 숨겨 둔 마지막 14일 실제값과의 평균 백분율 오차(MAPE), forecast score.py, 각 칸 1회")


def _forecast_chart(forecasts: list[dict[str, Any]]) -> str:
    """Return a horizontal grouped bar chart of forecast errors as inline SVG."""
    series = [("direct", "AI가 숫자를 직접", "bar-limit"), ("naive", "지난주 복사", "bar-base"), ("method", "코드가 고른 방법", "bar-code")]
    values = [item[key] for item in forecasts for key, _label, _css in series if _is_number(item[key])]
    top = max(5.0, ((max(values) if values else 5.0) // 5 + 1) * 5)
    label_width, plot_width, bar_height, bar_gap, group_gap, top_pad = 150, 560, 21, 3, 18, 56
    group_height = len(series) * (bar_height + bar_gap) + group_gap
    height = top_pad + group_height * len(forecasts) + 30
    parts = [f'<svg class="bars" viewBox="0 0 {label_width + plot_width + 70} {height}" role="img" aria-label="예측 오차 비교">']
    legend_x = label_width
    for _key, label, css in series:
        parts.append(f'<rect x="{legend_x}" y="10" width="20" height="20" class="{css}"/><text x="{legend_x + 28}" y="28" class="bar-legend">{label}</text>')
        legend_x += 48 + len(label) * 19
    for tick in range(0, int(top) + 1, 5 if top <= 30 else 10):
        x = label_width + tick / top * plot_width
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad - 6}" x2="{x:.1f}" y2="{height - 26}" class="bar-grid"/><text x="{x:.1f}" y="{height - 4}" class="bar-tick">{tick}%</text>')
    for index, item in enumerate(forecasts):
        y = top_pad + index * group_height
        parts.append(f'<text x="{label_width - 14}" y="{y + 42}" class="bar-label">{DATASET_SHORT.get(item["dataset"], "")} {item["model"]}</text>')
        for series_index, (key, _label, css) in enumerate(series):
            value = item[key]
            if not _is_number(value):
                continue
            bar_y = y + series_index * (bar_height + bar_gap)
            width = value / top * plot_width
            parts.append(f'<rect x="{label_width}" y="{bar_y}" width="{width:.1f}" height="{bar_height}" class="{css}"/>')
            parts.append(f'<text x="{label_width + width + 6:.1f}" y="{bar_y + 17}" class="bar-value">{value:.1f}%</text>')
    parts.append("</svg>")
    return "".join(parts)


def _slide_scenes() -> Slide:
    wanted = ("오류 안내의 예시를 그대로 붙여 넣음", "숫자는 진짜인데 뜻이 틀림", "한 곳에 매달려 나머지를 놓침", "주어지지 않은 숫자를 지어냄")
    scenes = _scenes()
    picked = [scene for title in wanted for scene in scenes if scene["title"] == title] or scenes[:4]
    cards = "".join(
        f'<div class="scene"><p class="scene-tag">{scene["tag"]}</p><h3>{scene["title"]}</h3><p>{scene["text"]}</p></div>'
        for scene in picked[:4]
    )
    body = f"""
<h2>작은 AI가 무너지는 장면들</h2>
<p class="lead">실행 기록(log.jsonl)에 AI의 답, 코드가 잡은 문제, 걸린 시간이 모두 남아 있습니다.</p>
<div class="scenes">{cards}</div>"""
    notes = (
        "<p>숫자보다 이런 장면이 체감에 좋습니다. 가장 무서운 것은 두 번째, '숫자는 진짜인데 뜻이 틀린' 경우입니다. 코드 검사로 잡을 수 없어 사람이 봐야 합니다.</p>"
        "<p>실제 기록이 궁금하시면 runs/_parallel_dev/ 아래 해당 폴더의 log.jsonl을 열어 드릴 수 있습니다. (개발 중 실행 기록)</p>"
    )
    return Slide("결과", body, notes, "개발 중 실행 기록 runs/_parallel_dev/ (docs/overview.html 한계 장면과 같은 내용)")


def _slide_cost(context: _Context) -> Slide:
    stats = context.stats
    worse, comparable = stats["direct_worse"]
    body = f"""
<h2>어디까지 로컬로 옮길 수 있나 (회사 노트북 실측 전 판단)</h2>
<div class="cols cols-even split">
  <div class="verdict verdict-good"><h3>옮겨 볼 만한 일</h3><ul>
    <li><b>정해진 목록에서 고르기, 분류</b> 열 역할 정답 쉬움·보통 {overview._e(_both_models(stats, 'roles_simple'))}</li>
    <li><b>사람이 기다리지 않는 반복 작업</b> 밤사이 대량 분류처럼 느려도 되는 일</li>
    <li><b>데이터가 밖으로 나가면 안 되는 일</b> 외부 AI에 보내지 않아도 됩니다</li></ul></div>
  <div class="verdict verdict-bad"><h3>클라우드 AI가 필요한 일</h3><ul>
    <li><b>여러 단계를 스스로 조사하는 일</b> 숨긴 사건 {overview._e(_both_models(stats, 'found'))}</li>
    <li><b>뜻을 이해해야 하는 판단</b> 숫자는 맞고 뜻이 틀린 오류는 코드로 못 잡습니다</li>
    <li><b>숫자 계산과 예측</b> AI 직접 예측이 기준선보다 나쁨 {worse}/{comparable}</li>
    <li><b>프로그램을 만드는 일 자체</b> 이 실습 코드는 Claude가 만들었습니다</li></ul></div>
</div>
<p class="takeaway-line">현실적인 분담: <b>만드는 일은 클라우드 AI, 매일 반복해서 돌리는 일은 로컬</b>.</p>"""
    notes = (
        "<p>비용 질문에 대한 지금까지의 답입니다. 회사가 아끼려는 것은 '매일 반복해서 돌리는 비용'입니다. 그중 정해진 틀 안에서 고르는 대량 작업은 로컬로 옮겨 볼 만합니다.</p>"
        "<p>반대로 스스로 조사하는 일, 뜻을 판단하는 일, 숫자를 다루는 일은 작은 모델에 맡기기 어렵습니다.</p>"
        "<p>회사 노트북에서 다시 잰 뒤 확정하겠습니다.</p>"
    )
    return Slide("판단", body, notes, "위 측정표 [실측]에서 계산, 분담 판단은 [추정]")


def _slide_router() -> Slide:
    flow = """
<ol class="router">
  <li class="tier tier-small"><b>2B 로컬</b><span>먼저 전부 처리</span></li>
  <li class="tier tier-mid"><b>4B 로컬</b><span>검증 실패·불일치·낮은 확신만</span></li>
  <li class="tier tier-cloud"><b>클라우드</b><span>그래도 남는 것만. 실제로 부르지 않고 건수·토큰·예상 비용만 셈</span></li>
</ol>"""
    rows = _voc_rows()
    if rows:
        table_rows = "".join(
            "<tr><td>{label}</td><td>{n}</td><td><b>{local}</b></td><td><b>{type_acc}</b></td><td>{sent}</td><td>{urg}</td><td>{ipm}</td><td>${cloud:.3f} / ${all_cloud:.3f}</td></tr>".format(
                label=overview._e(row["label"]),
                n=row["score"].get("n", "-"),
                local=_percent(row["score"].get("local_share")),
                type_acc=_percent(row["score"].get("type_accuracy")),
                sent=_percent(row["score"].get("sentiment_accuracy")),
                urg=_percent(row["score"].get("urgency_accuracy")),
                ipm=row["score"].get("items_per_minute", "-"),
                cloud=float(row["score"].get("cloud_cost_usd") or 0),
                all_cloud=float(row["score"].get("all_cloud_cost_usd") or 0),
            )
            for row in rows
        )
        urgency_4b = next((_percent(row["score"].get("urgency_accuracy")) for row in rows if row["label"] == VOC_ROUTES[1][1]), "-")
        result = f"""
<div class="voc-result">
  <p class="section-label">VOC 분류 [실측 · 1회 실행 · 문의 {overview._e(rows[0]["score"].get("n", "-"))}건]</p>
  <table class="voc-table"><thead><tr><th>경로</th><th>건수</th><th>로컬에서 끝냄</th><th>유형 정확도*</th><th>감정*</th><th>긴급도*</th><th>건/분</th><th>클라우드 예상 비용 / 전부 클라우드</th></tr></thead>
  <tbody>{table_rows}</tbody></table>
  <p class="voc-note">* 로컬에서 끝낸 건만 정답지와 대조. 클라우드 정확도는 아직 모릅니다(회사에서 측정). 비용은 Opus 5.5 단가 기준 [추정]입니다. 긴급도·감정은 넘김 규칙으로는 잘 안 잡혔고, 전부 4B로 돌려야 올랐습니다(긴급도 {urgency_4b}).</p>
</div>"""
        source = "[실측] " + ", ".join(f"runs/{row['run']}" for row in rows) + " (score_run), 비용은 [추정]"
        cascade = next((row["score"] for row in rows if row["label"] == VOC_ROUTES[2][1]), None)
        if cascade:
            status = (
                f"단계 넘기기로 클라우드에는 {_percent(1 - float(cascade.get('local_share') or 0))}만 보냈고, "
                f"로컬에서 끝낸 건의 유형 정확도는 {_percent(cascade.get('type_accuracy'))}였습니다."
            )
        else:
            status = "결과가 나왔습니다. 몇 %를 로컬에서 끝냈고 그때 정확도가 얼마인지가 비용 질문에 가장 직접적인 답입니다."
    else:
        result = """
<div class="voc-pending">
  <p class="pending-badge">진행 중</p>
  <p>VOC 분류 배치를 만드는 중입니다. 결과(runs/*_voc_*)가 생기면 이 자리에 <b>로컬에서 끝낸 비율, 그때의 정확도, 클라우드로 넘길 건수와 예상 비용</b>이 자동으로 채워집니다.</p>
</div>"""
        source = "docs/DECISIONS.md D-011, 결과 파일 없음(다시 만들면 채워짐)"
        status = "앞의 결과에서 로컬이 잘한 '정해진 목록에서 고르기'를 대량으로 시키는 실험입니다."
    body = f"""
<h2>추가 실험: 쉬운 건 로컬에서 끝내고, 어려운 것만 위로</h2>
<p class="lead">상담 문의 수백 건에 유형·감정·긴급도를 붙입니다. {status}</p>
{flow}
{result}"""
    notes = (
        "<p>하이브리드 라우터는 '작은 모델이 먼저, 안 되는 것만 큰 모델로'라는 구조입니다. 2B가 처리하고, 검증에 실패하거나 두 번 답이 다르거나 확신이 낮은 건만 4B로, 그래도 남는 것만 클라우드로 넘깁니다.</p>"
        "<p>클라우드는 이번에는 실제로 부르지 않습니다. API 키와 호출 승인이 없어서, 넘길 건수와 예상 토큰·비용만 셉니다.</p>"
    )
    return Slide("다음", body, notes, source)


def _slide_next(context: _Context) -> Slide:
    duration = _guide_duration()
    body = f"""
<h2>다음 단계</h2>
<ol class="next">
  <li><b>회사 노트북에서 다시 재기</b><span>반입 패키지의 start.bat 메뉴 7번(속도)과 4~6번(앱)을 같은 명령으로 돌립니다. 이 자료를 다시 만들면 숫자가 노트북 값으로 바뀝니다.</span></li>
  <li><b>Claude·Devin으로 직접 만들어 보기</b><span>따라하기(guide/README.md) 0~7단계. 단계마다 붙여 넣을 지시문, 확인할 것, 막히면 볼 정답 구현이 있습니다.{f' 소요: {overview._e(duration)}' if duration else ''}</span></li>
  <li><b>같은 일을 Claude에 맡겨 비교</b><span>따라하기 7단계. 같은 데이터로 클라우드 AI의 시간과 정답 수를 측정표 옆에 둡니다. 아직 비어 있습니다.</span></li>
  <li><b>여러 번 돌려 흔들림 보기</b><span>지금은 각 칸 1회입니다. 결론이 뒤집히지 않는지 반복 측정이 필요합니다.</span></li>
</ol>"""
    notes = (
        "<p>가장 먼저 할 일은 회사 노트북 실측입니다. 지금 숫자는 모두 제 PC 값입니다.</p>"
        "<p>직접 해 보실 때는 따라하기 문서를 Claude나 Devin에 한 단계씩 붙여 넣으시면 됩니다. 막히면 패키지 안의 정답 구현과 비교하시면 됩니다.</p>"
    )
    return Slide("다음", body, notes, "docs/measurements/05_scoreboard.md 5장, guide/README.md")


def _slide_package() -> Slide:
    rows = "".join(
        f"<tr><td><code>{overview._e(name)}</code></td><td class='size'>{overview._e(size)}</td><td>{overview._e(note)}</td></tr>"
        for name, size, note in _package_sizes()
    )
    body = f"""
<h2>사내 반입 패키지, 그리고 정해 주실 것</h2>
<div class="cols cols-package">
  <div>
    <p class="lead small-lead">GitHub Release로 올려 회사에서 내려받습니다. 설치·관리자 권한 없이 압축만 풀면 되고, 받은 뒤에는 인터넷이 필요 없습니다.</p>
    <table class="package"><thead><tr><th>파일</th><th>크기</th><th>내용</th></tr></thead><tbody>{rows}
    <tr><td><code>SHA256SUMS.txt</code></td><td class='size'>-</td><td>받은 파일이 깨지지 않았는지 메뉴 9번으로 확인</td></tr></tbody></table>
  </div>
  <div class="asks">
    <h3>확인·결정이 필요한 것</h3>
    <ul>
      <li>회사 노트북에서 압축 푼 실행 파일이 실행되는가</li>
      <li>사내에서 수 GB 파일을 내려받을 수 있는가</li>
      <li>반입용 저장소를 공개로 둘지, 비공개로 둘지</li>
      <li>실습 중심 앱을 하나로 좁힐지 (셋 다 하면 깁니다)</li>
    </ul>
    <p class="qa">질문 받겠습니다</p>
  </div>
</div>"""
    notes = (
        "<p>패키지는 코드·Python·엔진이 담긴 작은 압축 파일과 모델 파일로 나뉩니다. 모델 파일은 GitHub 제한 때문에 나눠 올립니다.</p>"
        "<p>오른쪽 네 가지는 제가 정할 수 없는 것들입니다. 특히 첫 두 가지는 회사 보안 정책에 달려 있어 첫 반입 때 확인해야 합니다.</p>"
    )
    return Slide("다음", body, notes, "docs/DECISIONS.md O-1, O-2, O-7, D-009, runtime/models 파일 크기")


# ---------- 문서 조립 ----------


def _document(slides: list[Slide], context: _Context) -> str:
    total = len(slides)
    sections = []
    for index, slide in enumerate(slides, start=1):
        progress = index / total * 100
        source = f'<span class="foot-source">출처: {overview._e(slide.source)}</span>' if slide.source else '<span class="foot-source"></span>'
        sections.append(
            f'<section class="slide {slide.variant}" id="s{index}" aria-label="{index}번 슬라이드">'
            f'<div class="progress" style="width:{progress:.2f}%"></div>'
            f'<div class="content">{slide.body}</div>'
            f'<footer class="foot"><span class="foot-section">{overview._e(slide.section)}</span>{source}<span class="foot-count">{index} / {total}</span></footer>'
            f'<aside class="notes">{slide.notes}</aside></section>'
        )
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>로컬 LLM 에이전트 실습 보고</title>
<style>{_CSS}</style></head>
<body>
<main class="deck">{''.join(sections)}</main>
<div class="notes-panel" id="notes" hidden><p class="notes-head">발표자 노트 <span class="notes-count"></span> <span class="notes-hint">N 키로 닫기</span></p><div class="notes-body"></div></div>
<nav class="pager" aria-label="슬라이드 이동"><button type="button" data-step="-1" aria-label="이전 슬라이드">이전</button><button type="button" data-step="1" aria-label="다음 슬라이드">다음</button></nav>
<script>{_JS}</script>
</body></html>
"""


_JS = """
(() => {
  const slides = Array.from(document.querySelectorAll('.slide'));
  const panel = document.getElementById('notes');
  const panelBody = panel.querySelector('.notes-body');
  const panelCount = panel.querySelector('.notes-count');
  const root = document.documentElement;
  let current = 0;

  function fit() {
    const availableHeight = panel.hidden ? window.innerHeight : window.innerHeight - panel.offsetHeight;
    const scale = Math.min(window.innerWidth / 1600, availableHeight / 900);
    root.style.setProperty('--scale', scale.toFixed(4));
    root.style.setProperty('--center-y', (availableHeight / 2) + 'px');
  }

  function show(target) {
    current = Math.max(0, Math.min(slides.length - 1, target));
    slides.forEach((slide, index) => slide.classList.toggle('is-current', index === current));
    const notes = slides[current].querySelector('.notes');
    panelBody.innerHTML = notes ? notes.innerHTML : '';
    panelCount.textContent = (current + 1) + ' / ' + slides.length;
    history.replaceState(null, '', '#' + (current + 1));
  }

  function toggleNotes() {
    panel.hidden = !panel.hidden;
    fit();
  }

  document.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const forward = ['ArrowRight', 'ArrowDown', 'PageDown', 'Enter'];
    const backward = ['ArrowLeft', 'ArrowUp', 'PageUp', 'Backspace'];
    if (event.code === 'Space') { event.preventDefault(); show(current + (event.shiftKey ? -1 : 1)); }
    else if (forward.includes(event.key)) { event.preventDefault(); show(current + 1); }
    else if (backward.includes(event.key)) { event.preventDefault(); show(current - 1); }
    else if (event.key === 'Home') { event.preventDefault(); show(0); }
    else if (event.key === 'End') { event.preventDefault(); show(slides.length - 1); }
    else if (event.code === 'KeyN') { toggleNotes(); }
  });
  document.querySelectorAll('.pager button').forEach((button) => {
    button.addEventListener('click', () => show(current + Number(button.dataset.step)));
  });
  window.addEventListener('resize', fit);
  const start = parseInt(location.hash.slice(1), 10);
  show(Number.isFinite(start) ? start - 1 : 0);
  fit();
})();
"""

_CSS = """
:root {
  --paper:#F4F6F5; --surface:#FFFFFF; --ink:#17212B; --muted:#56636F; --rule:#D3D9D6;
  --llm:#5A44A6; --llm-soft:#EAE6F6; --code:#11706A; --code-soft:#DCEEEB;
  --limit:#B2432C; --limit-soft:#F7E4DF; --base:#9AA5AE; --surround:#2A3137;
  --sans:"Pretendard","Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif;
  --num:"Bahnschrift","Segoe UI","Malgun Gothic",sans-serif;
  --scale:1; --center-y:50vh;
}
* { box-sizing:border-box; }
html, body { margin:0; height:100%; background:var(--surround); overflow:hidden; }
body { font-family:var(--sans); color:var(--ink); -webkit-font-smoothing:antialiased; }
.deck { position:fixed; inset:0; }
.slide {
  position:absolute; left:50%; top:var(--center-y); width:1600px; height:900px; margin:-450px 0 0 -800px;
  transform:scale(var(--scale)); transform-origin:center center; background:var(--paper);
  display:none; flex-direction:column; padding:68px 96px 0; overflow:hidden;
  font-size:27px; line-height:1.5;
}
.slide.is-current { display:flex; }
.progress { position:absolute; top:0; left:0; height:6px; background:var(--ink); }
.content { flex:1; min-height:0; display:flex; flex-direction:column; }
.notes { display:none; }
.foot { height:66px; flex:none; display:flex; align-items:center; gap:28px; border-top:1px solid var(--rule); font-size:17px; color:var(--muted); }
.foot-section { font-weight:700; color:var(--ink); min-width:72px; }
.foot-source { flex:1; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
.foot-count { font-family:var(--num); font-size:20px; font-variant-numeric:tabular-nums; color:var(--ink); }

h1, h2, h3 { margin:0; }
h2 { font-size:50px; line-height:1.22; letter-spacing:-1.2px; font-weight:700; max-width:1340px; margin-bottom:14px; }
h3 { font-size:30px; line-height:1.3; letter-spacing:-0.4px; }
.lead { font-size:29px; color:var(--muted); margin:0 0 34px; max-width:1260px; }
.small, .caveat { font-size:21px; color:var(--muted); line-height:1.55; }
.muted { color:var(--muted); font-size:21px; }
b { font-weight:700; }
code { font-family:Consolas,"D2Coding",monospace; font-size:0.82em; }
a { color:var(--code); }
.num { font-family:var(--num); font-weight:600; font-variant-numeric:tabular-nums; letter-spacing:-1px; line-height:1; }
.section-label { font-size:22px; font-weight:700; color:var(--muted); margin:0 0 14px; }
.section-label small { font-weight:400; font-size:18px; margin-left:10px; }

.cols { display:grid; gap:64px; flex:1; min-height:0; }
.cols-55 { grid-template-columns:1.05fr 1fr; align-items:start; }
.cols-even { grid-template-columns:1fr 1fr; gap:40px; align-items:start; flex:none; }
.cols-chart { grid-template-columns:1.55fr 1fr; gap:48px; align-items:center; }
.cols-package { grid-template-columns:1.6fr 1fr; gap:56px; }

/* cover */
.is-cover { background:var(--ink); color:#F4F6F5; }
.is-cover .progress { background:var(--code); }
.is-cover .foot { border-top-color:#3A4651; color:#9DAAB5; }
.is-cover .foot-section, .is-cover .foot-count { color:#F4F6F5; }
.cover { display:flex; flex-direction:column; justify-content:center; flex:1; }
.cover-kicker { font-size:26px; color:#9DD3CC; margin:0 0 26px; font-weight:700; }
.cover h1 { font-size:92px; line-height:1.14; letter-spacing:-3px; font-weight:700; }
.cover-lead { font-size:30px; color:#C4CED6; max-width:1080px; margin:34px 0 56px; }
.cover-facts { display:flex; gap:72px; margin:0; align-items:flex-end; }
.cover-facts dt { font-size:20px; color:#9DAAB5; margin-bottom:8px; }
.cover-facts dd { margin:0; font-family:var(--num); font-size:76px; font-weight:600; line-height:1; font-variant-numeric:tabular-nums; }
.cover-facts dd span { font-size:36px; color:#9DAAB5; margin-left:4px; }
.cover-facts dd.cover-machine { font-family:var(--sans); font-size:26px; font-weight:400; line-height:1.4; max-width:440px; color:#E2E8EC; }

/* why */
.questions { list-style:none; counter-reset:q; padding:0; margin:12px 0 0; display:grid; gap:30px; max-width:1240px; }
.questions li { counter-increment:q; display:grid; grid-template-columns:76px 260px 1fr; align-items:baseline; padding-bottom:28px; border-bottom:1px solid var(--rule); }
.questions li::before { content:counter(q); font-family:var(--num); font-size:56px; font-weight:600; color:var(--code); line-height:1; }
.questions b { font-size:38px; letter-spacing:-0.6px; }
.questions span { font-size:28px; color:#33404C; }

/* local llm */
.plain p { margin:0 0 22px; }
.pros-cons { list-style:none; padding:0; margin:0 0 26px; }
.pros-cons li { padding:10px 0 10px 34px; position:relative; }
.pros-cons li::before { content:""; position:absolute; left:0; top:24px; width:16px; height:16px; border-radius:50%; }
.pros-cons .pro::before { background:var(--code); }
.pros-cons .con::before { background:var(--limit); }
.spec { display:grid; gap:22px; }
.spec-card { background:var(--surface); border:1px solid var(--rule); border-radius:6px; padding:26px 30px; }
.spec-card.is-target { border-left:8px solid var(--code); }
.spec-name { font-size:22px; font-weight:700; color:var(--muted); margin:0 0 12px; }
.spec-card dl { display:grid; grid-template-columns:110px 1fr; gap:6px 18px; margin:0; font-size:25px; }
.spec-card dt { color:var(--muted); }
.spec-card dd { margin:0; }
.spec-warn { margin:16px 0 0; font-size:21px; color:var(--limit); font-weight:700; }

/* speed */
.speed { margin:6px 0 36px; }
.speed-caption { font-size:22px; color:var(--muted); margin:0 0 20px; }
.speed-row { display:grid; grid-template-columns:170px 1fr; align-items:center; gap:20px; margin-bottom:22px; }
.speed-model { font-family:var(--num); font-size:44px; font-weight:600; line-height:1; }
.speed-model small { display:block; font-family:var(--sans); font-size:18px; font-weight:400; color:var(--muted); margin-top:8px; }
.speed-track { display:flex; height:54px; }
.seg-read { background:#B9ACE3; }
.seg-write { background:var(--llm); }
.speed-label { margin:8px 0 0; font-size:22px; color:var(--muted); }
.label-read { color:#6E5DB5; }
.label-write { color:var(--llm); }
.takeaway { display:grid; grid-template-columns:220px 1fr; gap:30px; align-items:center; background:var(--surface); border:1px solid var(--rule); border-radius:6px; padding:26px 34px; }
.takeaway .num { font-size:100px; color:var(--llm); }
.takeaway p { margin:0; }

/* diagrams from build_overview */
.diagram-wrap { flex:1; min-height:0; display:flex; align-items:center; }
.diagram { width:100%; height:auto; max-height:100%; }
.diagram-wrap.is-wide .diagram { max-height:520px; }
.diagram .t { font-weight:700; fill:var(--ink); }
.diagram .s { fill:#46525E; font-size:12px; }
.diagram .warn { fill:var(--limit); font-size:12px; font-weight:700; }
.diagram rect { stroke-width:1.5; }
.diagram .llm { fill:var(--llm-soft); stroke:var(--llm); }
.diagram .code, .diagram .in { fill:var(--code-soft); stroke:var(--code); }
.diagram .out { fill:#E7EFE0; stroke:#4F7A35; }
.diagram .data { fill:#F3EBD9; stroke:#9A7430; }
.diagram .ans { fill:var(--limit-soft); stroke:var(--limit); }
.diagram .core { fill:#E8ECEA; stroke:#56636F; }
.diagram .app { fill:var(--surface); stroke:var(--ink); stroke-width:2; }
.diagram .score { fill:#F3EBD9; stroke:#9A7430; }
.legend { font-size:21px; color:var(--muted); margin:14px 0 0; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.key { display:inline-block; width:22px; height:22px; border-radius:4px; margin-left:18px; border:1.5px solid; }
.key:first-child { margin-left:0; }
.key-llm { background:var(--llm-soft); border-color:var(--llm); }
.key-code { background:var(--code-soft); border-color:var(--code); }
.key-out { background:#E7EFE0; border-color:#4F7A35; }
.inline-facts { list-style:none; padding:0; margin:10px 0 0; display:grid; grid-template-columns:repeat(3, 1fr); gap:32px; font-size:22px; color:#33404C; }
.inline-facts b { display:block; font-size:25px; color:var(--ink); margin-bottom:4px; }

/* design */
.split .role, .verdict { background:var(--surface); border:1px solid var(--rule); border-radius:6px; padding:26px 32px; }
.role-llm { border-top:8px solid var(--llm); }
.role-code { border-top:8px solid var(--code); }
.role h3 { margin-bottom:10px; }
.role-llm h3 { color:var(--llm); }
.role-code h3 { color:var(--code); }
.role ul, .verdict ul { margin:0; padding-left:28px; }
.role li { margin:8px 0; font-size:29px; }
.flow-label { margin:44px 0 0; }
.flow { list-style:none; counter-reset:f; padding:0; margin:8px 0 0; display:grid; grid-template-columns:repeat(4, 1fr); gap:0; }
.flow li { counter-increment:f; font-size:25px; line-height:1.4; padding:16px 24px 18px; border-left:1px solid var(--rule); }
.flow li:first-child { border-left:none; padding-left:0; }
.flow li::before { content:counter(f); display:block; font-family:var(--num); font-size:34px; font-weight:600; color:var(--code); line-height:1; margin-bottom:8px; }
.flow li:last-child::before { color:var(--limit); }

/* hidden events */
.steps { list-style:none; counter-reset:s; padding:0; margin:8px 0 36px; display:grid; grid-template-columns:repeat(3, 1fr); gap:36px; }
.steps li { counter-increment:s; font-size:24px; line-height:1.45; color:#33404C; }
.steps li::before { content:counter(s); font-family:var(--num); font-size:40px; font-weight:600; color:var(--code); display:block; line-height:1; margin-bottom:8px; }
.steps b { display:block; font-size:30px; color:var(--ink); margin-bottom:4px; }
.event-sets { display:grid; grid-template-columns:repeat(3, 1fr); gap:36px; }
.event-set h3 { font-size:26px; padding-bottom:8px; border-bottom:2px solid var(--ink); margin-bottom:10px; }
.event-set h3 small { font-size:19px; font-weight:400; color:var(--muted); margin-left:6px; }
.event-set ul { margin:0; padding-left:24px; font-size:25px; line-height:1.45; }
.event-set li { margin:10px 0; }

/* tables */
table { border-collapse:collapse; width:100%; }
th { text-align:left; font-weight:700; color:var(--muted); font-size:19px; }
.demo th, .demo td { padding:14px 18px; border-bottom:1px solid var(--rule); vertical-align:top; }
.demo td { font-size:25px; line-height:1.4; }
.demo .menu-no { font-family:var(--num); font-size:46px; font-weight:600; color:var(--code); width:110px; line-height:1; }
.demo .time { width:360px; font-family:var(--num); font-size:30px; font-variant-numeric:tabular-nums; }
.demo .time a { display:block; font-family:var(--sans); font-size:19px; margin-top:4px; }
.demo + .small { margin-top:18px; }

.matrix { font-size:26px; font-variant-numeric:tabular-nums; margin-top:4px; }
.matrix th, .matrix td { padding:12px 16px; border-bottom:1px solid var(--rule); white-space:nowrap; }
.matrix td { font-family:var(--num); }
.matrix td.dataset, .matrix td.model { font-family:var(--sans); }
.matrix td.dataset { font-weight:700; vertical-align:middle; }
.matrix tr.row-first td { border-top:2px solid var(--ink); }
.matrix .group-head th { color:var(--ink); font-size:21px; border-bottom:none; padding-bottom:0; }
.matrix .group-start { border-left:1px solid var(--rule); }
.matrix td small { font-family:var(--sans); font-size:16px; color:var(--muted); margin-left:4px; }
.matrix td.is-worse { color:var(--limit); font-weight:700; background:var(--limit-soft); }
.matrix td.pending { color:var(--muted); font-family:var(--sans); }
.caveat { margin:20px 0 0; max-width:1380px; }

.events { font-size:22px; margin-top:4px; }
.events th, .events td { padding:7px 14px; border-bottom:1px solid var(--rule); }
.events thead tr:first-child th { color:var(--ink); border-bottom:none; padding-bottom:0; }
.events td:nth-child(n+3), .events th:nth-child(n+3) { text-align:center; width:110px; }
.events thead tr:first-child th:nth-child(n+3) { text-align:center; }
.events .event-data { color:var(--muted); width:110px; }
.events .total td { border-top:2px solid var(--ink); border-bottom:none; font-family:var(--num); font-size:26px; }
.events .total td:nth-child(2) { font-family:var(--sans); font-size:22px; font-weight:700; }
.dot { display:inline-block; width:22px; height:22px; border-radius:50%; border:2.5px solid var(--ink); vertical-align:middle; }
.dot-yes { background:var(--code); border-color:var(--code); }
.dot-date { background:linear-gradient(90deg, var(--code) 50%, transparent 50%); border-color:var(--code); }
.dot-no { border-color:#B7C0C7; }
.dot-none { border-style:dashed; border-color:#B7C0C7; }
.legend .dot { margin-left:18px; }
.legend .dot:first-child { margin-left:0; }
.sr { position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); }

/* conclusions */
.tiles { display:grid; grid-template-columns:1fr 1fr; gap:26px 40px; flex:1; min-height:0; margin-top:8px; }
.tile { background:var(--surface); border:1px solid var(--rule); border-left:8px solid var(--base); border-radius:6px; padding:24px 32px; display:grid; grid-template-rows:auto auto 1fr; }
.tile-good { border-left-color:var(--code); }
.tile-bad { border-left-color:var(--limit); }
.tile .num { font-size:70px; margin:0 0 10px; }
.tile-good .num { color:var(--code); }
.tile-bad .num { color:var(--limit); }
.tile h3 { font-size:29px; margin-bottom:6px; }
.tile p:last-child { margin:0; font-size:22px; color:#33404C; line-height:1.45; }

/* forecast chart */
.chart-box { min-width:0; }
.bars { width:100%; height:auto; font-family:var(--sans); }
.bar-limit { fill:var(--limit); }
.bar-base { fill:var(--base); }
.bar-code { fill:var(--code); }
.bar-grid { stroke:var(--rule); stroke-width:1; }
.bar-tick { font-size:17px; fill:var(--muted); text-anchor:middle; font-family:var(--num); }
.bar-label { font-size:22px; fill:var(--ink); text-anchor:end; font-weight:700; }
.bar-value { font-size:17px; fill:#33404C; font-family:var(--num); }
.bar-legend { font-size:19px; fill:var(--ink); }
.side-facts p { margin:0 0 30px; font-size:23px; line-height:1.45; color:#33404C; }
.side-facts .num { display:block; font-size:92px; color:var(--ink); margin-bottom:8px; }
.side-facts .num-limit { color:var(--limit); }
.side-facts .small { font-size:20px; margin:0; }

/* scenes */
.scenes { display:grid; grid-template-columns:1fr 1fr; gap:40px 48px; }
.scene { border-left:6px solid var(--limit); padding:4px 0 4px 26px; }
.scene-tag { font-size:19px; font-weight:700; color:var(--limit); margin:0 0 4px; }
.scene h3 { font-size:31px; margin-bottom:8px; }
.scene p:last-child { margin:0; font-size:24px; line-height:1.5; color:#33404C; }

/* cost */
.verdict-good { border-top:8px solid var(--code); }
.verdict-bad { border-top:8px solid var(--limit); }
.verdict h3 { margin-bottom:12px; }
.verdict li { font-size:24px; line-height:1.45; margin:14px 0; color:#33404C; }
.verdict li b { display:block; font-size:28px; color:var(--ink); }
.takeaway-line { margin:26px 0 0; font-size:30px; }

/* router */
.router { list-style:none; padding:0; margin:0 0 34px; display:grid; grid-template-columns:repeat(3, 1fr); gap:0; }
.tier { padding:22px 30px 22px 30px; position:relative; border-top:8px solid; background:var(--surface); border-right:1px solid var(--rule); }
.tier b { display:block; font-size:34px; margin-bottom:6px; }
.tier span { font-size:22px; color:#33404C; line-height:1.4; display:block; }
.tier-small { border-top-color:var(--code); }
.tier-mid { border-top-color:var(--llm); }
.tier-cloud { border-top-color:var(--base); border-right:none; }
.tier:not(:last-child)::after { content:""; position:absolute; right:-14px; top:50%; width:24px; height:24px; background:var(--paper); border-top:3px solid var(--ink); border-right:3px solid var(--ink); transform:translateY(-50%) rotate(45deg); z-index:1; }
.voc-pending { border:2px dashed var(--base); border-radius:6px; padding:24px 32px; max-width:1300px; }
.voc-pending p { margin:0; font-size:24px; color:#33404C; }
.pending-badge { display:inline-block; font-size:20px !important; font-weight:700; color:var(--surface) !important; background:var(--muted); border-radius:4px; padding:2px 14px; margin-bottom:12px !important; }
.voc-table { width:100%; border-collapse:collapse; font-size:20px; margin-top:8px; } .voc-table th, .voc-table td { padding:8px 10px; border-bottom:1px solid #d9dee3; text-align:left; } .voc-table th { font-size:16px; color:var(--muted); font-weight:600; } .voc-note { font-size:16px; color:var(--muted); margin-top:10px; }

/* next */
.next { list-style:none; counter-reset:n; padding:0; margin:14px 0 0; display:grid; gap:20px; max-width:1360px; }
.next li { counter-increment:n; display:grid; grid-template-columns:70px 1fr; grid-template-rows:auto auto; column-gap:8px; padding-bottom:20px; border-bottom:1px solid var(--rule); }
.next li::before { content:counter(n); grid-row:span 2; font-family:var(--num); font-size:48px; font-weight:600; color:var(--code); line-height:1; }
.next b { font-size:31px; }
.next span { font-size:23px; color:#33404C; line-height:1.45; }

/* package */
.small-lead { font-size:23px; margin-bottom:22px; }
.package th, .package td { padding:11px 14px; border-bottom:1px solid var(--rule); font-size:20px; vertical-align:top; line-height:1.4; }
.package code { font-size:17px; overflow-wrap:anywhere; }
.package .size { font-family:var(--num); font-size:24px; white-space:nowrap; width:120px; }
.package td:first-child { width:36%; }
.asks { border-left:1px solid var(--rule); padding-left:44px; display:flex; flex-direction:column; }
.asks h3 { margin-bottom:14px; }
.asks ul { margin:0; padding-left:26px; font-size:23px; line-height:1.45; }
.asks li { margin:10px 0; }
.qa { margin-top:auto; margin-bottom:10px; font-size:44px; font-weight:700; letter-spacing:-1px; }

/* screen helpers */
.notes-panel { position:fixed; left:0; right:0; bottom:0; height:30vh; min-height:150px; background:#FBFBF8; border-top:4px solid var(--code); padding:14px 28px; overflow:auto; font-size:17px; line-height:1.6; color:var(--ink); z-index:10; }
.notes-panel[hidden] { display:none; }
.notes-head { margin:0 0 6px; font-weight:700; }
.notes-count, .notes-hint { font-weight:400; color:var(--muted); margin-left:10px; }
.notes-body p { margin:0 0 8px; max-width:78ch; }
.pager { position:fixed; right:14px; bottom:14px; display:flex; gap:6px; opacity:0; transition:opacity .2s; z-index:11; }
.pager:hover, .pager:focus-within { opacity:1; }
.pager button { font:inherit; font-size:14px; background:var(--surface); color:var(--ink); border:1px solid var(--rule); border-radius:4px; padding:6px 12px; cursor:pointer; }
.pager button:focus-visible, a:focus-visible { outline:3px solid var(--code); outline-offset:2px; }
@media (prefers-reduced-motion: reduce) { .pager { transition:none; } }

@media print {
  @page { size:1600px 900px; margin:0; }
  html, body { background:var(--paper); overflow:visible; height:auto; }
  .deck { position:static; }
  .slide { display:flex !important; position:relative; left:auto; top:auto; margin:0; transform:none; break-after:page; page-break-after:always; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
  .notes-panel, .pager { display:none !important; }
}
"""


if __name__ == "__main__":
    sys.exit(main())
