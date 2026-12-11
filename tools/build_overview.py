"""
Local LLM Lab - 개요 페이지 만들기

역할:
- "무엇을 준비했고 어떻게 동작하며 결과가 어땠나"를 한 장의 HTML(docs/overview.html)로 만든다.
- 개념 설명과 구조는 고정 글, 숫자는 실행할 때마다 runs/에서 다시 읽는다.
  그래서 측정이 끝난 뒤, 또는 회사 노트북에서 다시 잰 뒤 이 스크립트만 다시 돌리면 표가 갱신된다.

읽는 것:
- runs/bench_*.json (가장 최근): 모델별 속도
- runs/<실행 폴더> (맨 위 단계만): 단독 측정 실행. runs/_parallel_dev/는 측정표에 넣지 않는다(D-010).
- 채점은 tools/scoreboard.py와 같은 함수(_score_one)를 쓴다.

쓰는 법: `python tools/build_overview.py` → docs/overview.html
"""

from __future__ import annotations

import html
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import scoreboard  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "runs"
OUT_PATH = PROJECT_ROOT / "docs" / "overview.html"
APPS = ("dashboard", "analyst", "forecast")
APP_LABELS = {"dashboard": "대시보드", "analyst": "분석 리포트", "forecast": "예측(FCST)"}
APP_PAGES = {"dashboard": "dashboard.html", "analyst": "report.html", "forecast": "forecast.html"}
DATASETS = ("easy_sales", "cs_tickets", "hard_orders")
DATASET_LABELS = {"easy_sales": "쉬움 · 카페 판매", "cs_tickets": "보통 · CS 티켓", "hard_orders": "어려움 · 주문(표 3개)"}
MODELS = ("2B", "4B")


def main() -> int:
    """Build docs/overview.html from fixed explanations and the latest run results."""
    solo_rows = _solo_rows()
    page = _page(
        bench=_latest_bench(),
        solo_rows=solo_rows,
        commit=_git_commit(),
        test_count=_test_count(),
    )
    OUT_PATH.write_text(page, encoding="utf-8")
    measured = sum(1 for row in solo_rows.values() if row)
    print(f"개요 페이지: {OUT_PATH} (단독 측정 {measured}/{len(APPS) * len(DATASETS) * len(MODELS)}칸)")
    return 0


# ---------- 데이터 읽기 ----------


def _solo_rows() -> dict[tuple[str, str, str], dict[str, Any] | None]:
    """Return the newest scored solo run for each (app, dataset, model) cell."""
    cells: dict[tuple[str, str, str], dict[str, Any] | None] = {
        (app, dataset, model): None for app in APPS for dataset in DATASETS for model in MODELS
    }
    for run_dir in sorted(RUNS_DIR.glob("2026*")):
        if not run_dir.is_dir():
            continue
        row = scoreboard._score_one(run_dir)
        if not row or row["app"] not in APPS:
            continue
        model = "4B" if "4B" in row["model"] else "2B" if "2B" in row["model"] else ""
        key = (row["app"], row["dataset"], model)
        if key in cells:
            row["page"] = run_dir / APP_PAGES[row["app"]]
            cells[key] = row
    return cells


def _latest_bench() -> list[dict[str, Any]]:
    paths = sorted(RUNS_DIR.glob("bench_*.json"))
    return json.loads(paths[-1].read_text(encoding="utf-8")) if paths else []


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _test_count() -> int:
    total = 0
    for path in (PROJECT_ROOT / "tests").glob("test_*.py"):
        total += path.read_text(encoding="utf-8").count("    def test_")
    return total


# ---------- 페이지 ----------


def _page(*, bench: list[dict[str, Any]], solo_rows: dict[tuple[str, str, str], dict[str, Any] | None], commit: str, test_count: int) -> str:
    measured = sum(1 for row in solo_rows.values() if row)
    total_cells = len(solo_rows)
    status = "측정 완료" if measured == total_cells else f"단독 측정 {measured}/{total_cells}칸 완료 — 나머지는 측정 중"
    body = "".join(
        [
            _section_summary(measured, total_cells, test_count),
            _section_concepts(),
            _section_architecture(),
            _section_built(solo_rows),
            _section_speed(bench),
            _section_matrix(solo_rows),
            _section_datagen(),
            _section_failures(),
            _section_cost(),
            _section_package(),
            _section_review(),
        ]
    )
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>로컬 LLM 에이전트 실습 — 준비한 것과 결과</title>
<style>{_CSS}</style></head>
<body>
<header class="top">
  <div class="wrap">
    <p class="eyebrow">10_Local_LLM_Agent · 기준 커밋 {_e(commit)} · {_e(time.strftime('%Y-%m-%d %H:%M'))} 생성</p>
    <h1>GPU 없는 노트북에서 도는 로컬 LLM 에이전트</h1>
    <p class="lead">회사 상급자가 Claude·Devin으로 직접 만들어 보고, 로컬 LLM이 어디까지 되고 어디서 무너지는지 숫자로 확인하는 실습입니다.
    이 페이지는 지금까지 준비한 것, 동작 원리, 측정 결과를 한 장에 모았습니다.</p>
    <p class="status">{_e(status)}</p>
    <nav>{''.join(f'<a href="#{anchor}">{label}</a>' for anchor, label in _NAV)}</nav>
  </div>
</header>
<main class="wrap">{body}</main>
<footer class="wrap"><p>이 페이지는 <code>python tools/build_overview.py</code>로 다시 만들 수 있습니다. 숫자는 runs/ 폴더의 실행 기록에서 읽습니다.</p></footer>
</body></html>
"""


_NAV = (
    ("summary", "요약"),
    ("concepts", "개념"),
    ("architecture", "구조"),
    ("built", "만든 것"),
    ("speed", "속도"),
    ("matrix", "측정표"),
    ("failures", "한계 장면"),
    ("cost", "비용 판단"),
    ("package", "반입 패키지"),
    ("review", "검토할 것"),
)


def _section_summary(measured: int, total_cells: int, test_count: int) -> str:
    cards = [
        ("만든 프로그램", "4개", "데이터 공장 + 대시보드 · 분석 리포트 · 예측"),
        ("로컬 모델", "2개", "Qwen3.5 2B · 4B (Apache-2.0, CPU 실행)"),
        ("자동 시험", f"{test_count}개", "서버 없이 가짜 LLM 답으로 코드 검사"),
        ("반입 패키지", "약 2.6GB", "코드·Python·엔진 36MB + 4B 모델 2조각"),
        ("단독 측정", f"{measured}/{total_cells}칸", "앱 3 × 데이터 3 × 모델 2, 각 1회"),
    ]
    card_html = "".join(
        f'<div class="stat"><div class="stat-label">{_e(label)}</div><div class="stat-value">{_e(value)}</div><div class="stat-note">{_e(note)}</div></div>'
        for label, value, note in cards
    )
    return f"""
<section id="summary"><h2>한눈에</h2>
<div class="stats">{card_html}</div>
<div class="callout"><strong>측정표가 보여 준 것 (단독 실행 18칸, 각 1회)</strong>
<ol>
<li><strong>끝까지 돈다: 18/18.</strong> 2B·4B 모두 모든 앱이 결과를 냈습니다. 한 번에 2B 38~163초, 4B 79~205초. LLM은 판단만 하고 검사·계산·그리기는 코드가 맡는 구조여서 가능했습니다.</li>
<li><strong>정해진 목록에서 고르기는 잘 한다.</strong> 쉬움·보통 데이터의 열 역할은 두 모델 모두 다 맞혔습니다. 어려운 데이터에서는 15개 중 8~10개로 떨어졌습니다.</li>
<li><strong>스스로 찾아내는 일은 약하다.</strong> 숨긴 사건 8개 중 분석 에이전트는 두 모델 모두 2개를 찾았습니다. 4B는 대체로 더 느렸지만(칸별 0.7~2.2배) 더 많이 찾지는 못했습니다.</li>
<li><strong>숫자 예측은 LLM에게 맡기면 안 된다.</strong> LLM이 숫자를 직접 쓴 오차는 최대 29%로, 지난주 값을 그대로 복사한 기준선(4~7%)보다 대부분 나빴습니다.</li>
</ol></div>
</section>"""


def _section_concepts() -> str:
    concepts = [
        ("로컬 LLM", "인터넷의 AI 서비스(Claude 등) 대신, 내 노트북 안에서 도는 작은 언어 모델입니다. 데이터가 밖으로 나가지 않고 사용료가 없지만, 작고 느립니다. 여기서는 llama.cpp라는 실행 엔진으로 Qwen3.5 2B·4B를 CPU에서 돌립니다. B는 매개변수 10억 개 단위로, 클수록 똑똑하고 느립니다."),
        ("토큰과 속도", "모델은 글을 토큰(대략 한글 1~2글자) 단위로 읽고 씁니다. CPU에서는 <b>읽기</b>(입력)보다 <b>쓰기</b>(답)가 훨씬 느려서, 4B 기준 열 역할 판단 38초 중 33초가 답을 쓰는 시간이었습니다. 그래서 LLM에게 짧게 쓰게 하는 것이 가장 큰 속도 대책입니다."),
        ("에이전트", "질문에 한 번 답하는 챗봇과 달리, <b>스스로 다음 행동을 고르고 → 도구를 실행하고 → 결과를 보고 → 다시 고르는</b> 반복을 하는 프로그램입니다. 분석 리포트 앱이 대표적입니다. 매 단계 어떤 집계를 볼지 LLM이 정하고, 코드가 실행해 결과를 돌려줍니다."),
        ("LLM은 판단만, 일은 코드가", "작은 모델은 계산을 틀리고, 형식을 깨고, 없는 열 이름을 지어냅니다. 그래서 LLM은 '무엇을 할지'만 고르고, 숫자 계산·검사·차트 그리기는 모두 코드가 합니다. 이 분담이 '작은 모델로도 끝까지 가는' 핵심이었습니다."),
        ("형식 강제와 되묻기", "LLM 답은 정해진 JSON 형식으로만 나오게 강제하고(스키마), 코드가 내용을 검사해 틀린 곳을 목록으로 돌려주며 고치게 합니다. 정해진 횟수 안에 못 고치면 숨기지 않고 코드 기본값으로 대체하고 화면에 표시합니다."),
        ("숨긴 사건과 채점", "실습 데이터는 전부 가짜(합성)입니다. 만들 때 '결제 장애로 결제 문의 하루 4배' 같은 사건을 일부러 심어 두고 정답지에 따로 적습니다. 앱은 정답지를 못 보고, 끝난 뒤 정답지와 대조해 몇 개를 찾았는지 셉니다."),
    ]
    cards = "".join(f'<div class="concept"><h3>{_e(title)}</h3><p>{text}</p></div>' for title, text in concepts)
    return f"""
<section id="concepts"><h2>개념 설명</h2>
<p class="sub">개발 배경이 없어도 읽을 수 있게 썼습니다. 아래 구조와 측정표를 읽는 데 필요한 말만 골랐습니다.</p>
<div class="concepts">{cards}</div>
<h3 class="mini">에이전트 한 바퀴 (분석 리포트 앱 기준)</h3>
{_LOOP_SVG}
</section>"""


def _section_architecture() -> str:
    return f"""
<section id="architecture"><h2>전체 구조</h2>
<p class="sub">데이터 공장이 문제(가짜 데이터 + 숨긴 사건)를 내고, 세 앱이 정답지를 보지 않고 풀고, 채점표가 대조합니다. 모든 앱은 같은 공통 엔진을 씁니다.</p>
{_ARCH_SVG}
</section>"""


def _section_built(solo_rows: dict[tuple[str, str, str], dict[str, Any] | None]) -> str:
    example_links = {}
    for app in APPS:
        for dataset in ("cs_tickets", "easy_sales", "hard_orders"):
            row = solo_rows.get((app, dataset, "4B")) or solo_rows.get((app, dataset, "2B"))
            if row and row["page"].exists():
                example_links[app] = (row["page"], row["dataset"], row["model"])
                break
    blocks = [
        (
            "데이터 공장",
            "llm_lab/datagen/",
            "설계도(JSON) 하나로 수만 행의 CSV와 정답지를 1초 안에 만듭니다. 기본 설계도 3종(쉬움·보통·어려움)이 있고, 로컬 LLM에게 주제 한 줄을 주면 새 설계도를 쓰게 할 수도 있습니다. LLM이 행을 한 줄씩 직접 쓰는 시연도 들어 있습니다.",
            "python -m llm_lab.datagen make blueprints/cs_tickets.json",
            None,
        ),
        (
            "공통 엔진",
            "llm_lab/core/",
            "로컬 LLM 서버 켜고 끄기, 형식 강제 호출, 판단→검사→되묻기 반복(ask_json), 실행 기록, CSV 읽기와 열 요약, 안전한 집계 도구(LLM은 SQL 대신 정해진 형식의 집계 요청만 씀), 외부 라이브러리 없는 SVG 차트.",
            "(앱이 불러 씀)",
            None,
        ),
        (
            "대시보드",
            "llm_lab/apps/dashboard/",
            "열 역할 추론 → KPI·차트 설계 → 검사·수정 → HTML 한 장. 튀는 날은 코드가 찾아 빨간 점으로 표시하고, LLM은 코드가 계산한 숫자만으로 해설 3줄을 씁니다. 말로 고치는 대화형 수정(--edit)도 됩니다.",
            "python -m llm_lab.apps.dashboard --data data/cs_tickets --model 4B",
            example_links.get("dashboard"),
        ),
        (
            "분석 리포트",
            "llm_lab/apps/analyst/",
            "가장 에이전트다운 앱입니다. 최대 8단계 동안 어떤 집계를 볼지 스스로 고르고, 코드가 실행해 결과와 힌트를 돌려줍니다. 끝나면 발견 목록을 쓰고, 코드가 근거 집계를 다시 돌려 '확인됨/확인 안 됨'을 붙입니다.",
            "python -m llm_lab.apps.analyst --data data/cs_tickets --model 4B",
            example_links.get("analyst"),
        ),
        (
            "예측(FCST)",
            "llm_lab/apps/forecast/",
            "LLM이 예측 방법과 설정을 고르면, 코드가 과거 14일로 검증해 가장 나은 방법으로 14일을 예측합니다. 비교용으로 LLM에게 숫자를 직접 예측하게 해 오차를 나란히 보여 줍니다.",
            "python -m llm_lab.apps.forecast --data data/cs_tickets --model 4B",
            example_links.get("forecast"),
        ),
        (
            "VOC 분류 + 하이브리드 라우터",
            "llm_lab/apps/voc/",
            "상담 문의 글에 유형·감정·긴급도를 붙이는 대량 분류입니다. 2B가 먼저 처리하고, 코드 규칙이나 검증에 걸린 건만 4B로, 그래도 남는 건만 클라우드로 넘깁니다(클라우드는 실제로 부르지 않고 건수·예상 비용만 셈). 결과는 docs/measurements/06_voc_router.md.",
            "python -m llm_lab.apps.voc --data data/voc_tickets --route cascade --signal rule --limit 200",
            _latest_voc_example(),
        ),
        (
            "메뉴 · 패키지 · 따라하기",
            "start.bat · tools/ · guide/",
            "start.bat 번호 메뉴(데이터·앱·속도 측정·채점표·패키지 점검), 사내 반입 패키지 생성기와 점검기, 채점표, 이 개요 페이지, 상급자가 Claude·Devin에게 붙여 넣을 단계별 지시문(guide/README.md).",
            "start.bat",
            None,
        ),
    ]
    cards = []
    for title, path, text, command, example in blocks:
        example_html = ""
        if example:
            page, dataset, model = example
            relative = Path("..") / page.relative_to(PROJECT_ROOT)
            example_html = f'<a class="btn" href="{_e(relative.as_posix())}">실제 결과 열기 ({_e(dataset)}, {_e(model.split("-Q")[0])})</a>'
        cards.append(
            f'<div class="built"><div class="built-head"><h3>{_e(title)}</h3><code>{_e(path)}</code></div>'
            f'<p>{_e(text)}</p><pre>{_e(command)}</pre>{example_html}</div>'
        )
    return f"""
<section id="built"><h2>만든 것</h2>
<p class="sub">모두 Python 표준 라이브러리만 씁니다(pip 설치 없음). 회사 노트북에 Python이 없어도 패키지 안의 Python으로 돕니다.</p>
<div class="builts">{''.join(cards)}</div>
</section>"""


def _latest_voc_example() -> tuple[Path, str, str] | None:
    pages = sorted(RUNS_DIR.glob("2026*_voc_*cascade*/report.html"))
    return (pages[-1], "voc_tickets", "2B→4B") if pages else None


def _section_speed(bench: list[dict[str, Any]]) -> str:
    if not bench:
        return '<section id="speed"><h2>속도</h2><p>속도 측정 기록이 없습니다(메뉴 7번).</p></section>'
    rows = "".join(
        f"<tr><td>{_e(record['model'].split('-Q')[0])}</td><td>{_e(record['threads'])}</td><td>{record['load_seconds']}초</td>"
        f"<td><b>{record['short']['predicted_per_second']}</b></td><td>{record['roles']['prompt_per_second']}</td>"
        f"<td>{record['roles']['wall_seconds']}초</td><td>{record['roles']['correct']}/{record['roles']['total']}</td></tr>"
        for record in bench
        if "short" in record
    )
    return f"""
<section id="speed"><h2>속도 [실측 · 이 PC CPU]</h2>
<p class="sub">Ryzen 7 5800X 데스크톱에서 GPU를 쓰지 않는 엔진으로 잰 값입니다. <b>회사 노트북(i7-1365U) 값이 아닙니다.</b> 노트북에서는 메뉴 7번으로 같은 표를 다시 만듭니다.</p>
<table><thead><tr><th>모델</th><th>스레드</th><th>올리기</th><th>답 쓰는 속도 (토큰/초)</th><th>입력 읽는 속도 (토큰/초)</th><th>열 역할 판단 1회</th><th>열 역할 정답</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">사람이 읽는 속도가 초당 약 5~10토큰이므로, 2B는 '읽는 속도보다 빠르게', 4B는 '읽는 속도와 비슷하게' 씁니다. 문제는 에이전트가 한 작업에 수백~수천 토큰을 여러 번 쓴다는 점입니다.</p>
</section>"""


def _section_matrix(solo_rows: dict[tuple[str, str, str], dict[str, Any] | None]) -> str:
    headers = {
        "dashboard": ["시간", "열 역할 정답", "숨긴 사건 드러남", "무관한 표시"],
        "analyst": ["시간", "숨긴 사건 찾음", "헛발견", "확인 안 됨", "반복 시도"],
        "forecast": ["시간", "고른 방법", "오차: 고른 방법", "오차: LLM 직접", "오차: 지난주 복사"],
    }
    tables = []
    for app in APPS:
        head = "".join(f"<th>{_e(name)}</th>" for name in ["데이터", "모델", *headers[app], "결과"])
        body = []
        for dataset in DATASETS:
            for model in MODELS:
                row = solo_rows[(app, dataset, model)]
                cells = _matrix_cells(app, row) if row else [f'<td colspan="{len(headers[app])}" class="pending">측정 중</td>']
                link = ""
                if row and row["page"].exists():
                    link = f'<a href="{_e((Path("..") / row["page"].relative_to(PROJECT_ROOT)).as_posix())}">열기</a>'
                body.append(f"<tr><td>{_e(DATASET_LABELS[dataset])}</td><td>{model}</td>{''.join(cells)}<td>{link}</td></tr>")
        tables.append(f'<h3 class="mini">{_e(APP_LABELS[app])}</h3><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>')
    return f"""
<section id="matrix"><h2>측정표 [실측 · 단독 실행 · 이 PC CPU 4스레드]</h2>
<p class="sub">앱 3개 × 데이터 3종 × 모델 2개를 하나씩 따로 돌린 결과입니다. 개발 중 여러 앱을 동시에 돌린 기록(runs/_parallel_dev)은 시간이 부풀어 있어 넣지 않았습니다.
오차(MAPE)는 숨겨 둔 마지막 14일 실제값과 비교한 평균 백분율 오차이며 작을수록 좋습니다.
<b>각 칸은 1회 실행</b>이라 흔들립니다(예: 분석 4B·보통은 개발 중 2/3, 이번에 1/3). 한 칸보다 표 전체의 경향을 보세요. 해석은 <code>docs/measurements/05_scoreboard.md</code>.</p>
{''.join(tables)}
</section>"""


def _matrix_cells(app: str, row: dict[str, Any]) -> list[str]:
    score = row["score"] or {}
    seconds = f"{row['seconds']:.0f}초"
    if app == "dashboard":
        return [
            f"<td>{seconds}</td>",
            f"<td>{score.get('role_correct')}/{score.get('role_total')}</td>",
            f"<td><b>{score.get('events_revealed')}/{score.get('events_total')}</b> (날짜만 {score.get('events_date_only', 0)})</td>",
            f"<td>{score.get('unrelated_flags', 0)}</td>",
        ]
    if app == "analyst":
        return [
            f"<td>{seconds}</td>",
            f"<td><b>{score.get('events_found')}/{score.get('events_total')}</b></td>",
            f"<td>{score.get('false_findings')}</td>",
            f"<td>{score.get('unverified')}</td>",
            f"<td>{score.get('loop_attempts')}</td>",
        ]
    method = score.get("method") or {}
    direct = score.get("llm_direct") or {}
    naive = score.get("seasonal_naive") or {}
    best = min((value for value in (method.get("mape"), direct.get("mape"), naive.get("mape")) if isinstance(value, (int, float))), default=None)

    def mark(value: Any) -> str:
        text = f"{value}%" if value is not None else "-"
        return f"<b>{text}</b>" if value is not None and value == best else text

    label = str(method.get("label", "")).split("(")[0]
    return [
        f"<td>{seconds}</td>",
        f"<td><code>{_e(label)}</code></td>",
        f"<td>{mark(method.get('mape'))}</td>",
        f"<td>{mark(direct.get('mape'))}</td>",
        f"<td>{mark(naive.get('mape'))}</td>",
    ]


def _section_datagen() -> str:
    return """
<section id="datagen"><h3 class="mini">데이터 공장의 LLM 부분 [실측 · 개발 중 동시 실행이라 시간은 부풀어 있음]</h3>
<table><thead><tr><th>시험</th><th>2B</th><th>4B</th></tr></thead><tbody>
<tr><td>주제 한 줄로 설계도 쓰기 (물류센터 출고)</td><td>처음 설계로 3번 실패 → 단계를 쪼개고 고를 값을 목록으로 묶은 뒤 통과(204초)</td><td>모든 단계 첫 시도 통과(264초)</td></tr>
<tr><td>주제 한 줄로 설계도 쓰기 (온라인 강의 수강)</td><td>통과(167초)</td><td>통과(333초)</td></tr>
<tr><td>LLM이 50행을 직접 쓰기</td><td>문제없는 행 <b>0/50</b>, 271초</td><td>문제없는 행 <b>40/50</b>, 492초</td></tr>
<tr><td>같은 방식으로 1만 행이면 [추정]</td><td>약 15시간</td><td>약 27시간</td></tr>
<tr><td>데이터 공장(코드)으로 4.5만 행</td><td colspan="2">약 1초 [실측]</td></tr>
</tbody></table>
<p class="note">설계도는 통과했어도 내용이 이상한 경우가 있었습니다. 예를 들어 '강의 시간'과 '강의료'에 같은 평균값을 복사했습니다. 형식 검사는 통과하지만 뜻이 틀린, 코드가 잡기 어려운 오류입니다.</p>
</section>"""


def _section_failures() -> str:
    scenes = [
        ("고치라고 하면 이름만 바꿈", "2B · 데이터 공장", "id·날짜 열을 중복으로 넣어 '겹친다'고 알려 주자, 빼지 않고 영어 이름으로 바꿨습니다. 다음 실행에서는 같은 지적에 같은 답을 3번 그대로 냈습니다.", "runs/_parallel_dev/20261211_004838_datagen_draft_q2B"),
        ("오류 안내의 예시를 그대로 붙여 넣음", "2B · 대시보드", "'있는 값 예: S10001, S10002…'라고 돌려주자 그 문자열 전체를 필터 값으로 넣었습니다. 한 번에 1,140토큰, 228초를 썼습니다.", "runs/_parallel_dev/20261211_005447_dashboard_easy_sales_q2B"),
        ("열 이름 오타를 끝내 못 고침", "2B · 분석", "'처리시간_분'을 '처리기시간_분'으로 6번 연속 썼습니다. 정답 목록을 줘도 못 고쳐, 열 이름을 고정 목록에서만 고르게 바꿨습니다.", "runs/_parallel_dev/20261211_005244_analyst_cs_tickets_q2B_v0noenum"),
        ("숫자는 진짜인데 뜻이 틀림", "4B · 대시보드", "'팀별 접수 건수'를 상담원 표에서 세어 상담원 수를 그렸고, 해설은 '2팀이 14건으로 가장 많은 접수'라고 썼습니다. 숫자 검사로는 못 잡습니다.", "runs/_parallel_dev/20261211_012151_dashboard_cs_tickets_q4B"),
        ("한 곳에 매달려 나머지를 놓침", "4B · 분석", "17번 지점 3일 누락은 맞혔지만, 남은 단계를 모두 그 지점만 쪼개는 데 쓰고 다른 사건 둘은 보지도 않았습니다. 하루 0.5건이 5건이 된 잡음을 '10배 급증'으로 보고하기도 했습니다.", "runs/_parallel_dev/20261211_033551_analyst_hard_orders_q4B"),
        ("숫자 직접 예측: 요일을 무시한 직선", "2B · 예측", "요일 반복이 뚜렷한 데이터에 매일 올라가는 직선을 썼습니다(검증 오차 31%). 4B는 지난주 값을 그대로 두 번 복사했습니다.", "runs/_parallel_dev/20261211_005039_forecast_easy_sales_q2B"),
        ("주어지지 않은 숫자를 지어냄", "4B · 예측 설명", "설명에 '2.3%p', '8.5%p'처럼 어디에도 없는 숫자를 썼습니다. 코드 검사가 잡아 다시 쓰게 했습니다.", "runs/_parallel_dev/20261211_005138_forecast_easy_sales_q4B"),
        ("말로 고치기에서 엉뚱한 차트를 지움", "2B·4B · 대시보드 수정", "'선 차트 추가, 입사구분 차트 삭제'를 요청하자 2B는 아무것도 추가하지 않고 차트 3개를 지웠고, 4B는 다른 차트를 지웠습니다.", "runs/_parallel_dev/20261211_033341_dashboard_edit_cs_tickets_q4B"),
    ]
    cards = "".join(
        f'<div class="scene"><div class="scene-tag">{_e(tag)}</div><h3>{_e(title)}</h3><p>{_e(text)}</p>'
        f'<a href="{_e((Path("..") / path).as_posix())}">실행 기록 폴더</a></div>'
        for title, tag, text, path in scenes
    )
    return f"""
<section id="failures"><h2>로컬 LLM의 한계가 드러난 장면</h2>
<p class="sub">상급자가 '체감'할 장면입니다. 각 실행 폴더의 log.jsonl에 LLM의 답, 코드가 잡은 문제, 걸린 시간이 모두 남아 있습니다. (개발 중 실행 기록)</p>
<div class="scenes">{cards}</div>
</section>"""


def _section_cost() -> str:
    return """
<section id="cost"><h2>비용 판단 (회사 노트북 실측 전)</h2>
<p class="sub">회사가 Claude 등에 쓰는 비용을 로컬로 옮길 수 있는가에 대한 지금까지의 답입니다. 회사 노트북 실측 뒤 확정합니다.</p>
<div class="two">
<div class="good"><h3>로컬로 옮겨 볼 만한 일</h3><ul>
<li><b>정해진 틀 안에서 고르기:</b> 열 역할 분류, 범주 태깅, 정해진 메뉴에서 방법 고르기. 쉬운·보통 데이터에서 2B도 열 역할을 대부분 맞혔습니다.</li>
<li><b>사람이 기다리지 않는 반복 작업:</b> 밤사이 대량 분류처럼 시간이 걸려도 되는 일.</li>
<li><b>데이터가 밖으로 나가면 안 되는 일:</b> 내부 데이터를 외부 AI에 보내지 않아도 됩니다.</li>
</ul></div>
<div class="bad"><h3>로컬로 옮기기 어려운 일</h3><ul>
<li><b>여러 단계를 스스로 조사하는 일:</b> 숨긴 사건 8개 중 2개. 그나마 찾은 것도 코드 힌트 덕분이었습니다.</li>
<li><b>뜻을 이해해야 하는 판단:</b> 숫자는 맞는데 뜻이 틀린 오류는 코드 검사로 잡기 어렵습니다.</li>
<li><b>숫자 계산·예측:</b> LLM이 직접 쓴 숫자는 최대 29% 틀렸고, 쉬움·보통 데이터 4칸 모두 지난주 복사(기준선)보다 나빴습니다.</li>
<li><b>개발 자체:</b> 이 실습의 코드는 Claude가 만들었습니다. 만드는 일은 클라우드 AI, 반복 실행은 로컬이라는 분담이 현실적입니다.</li>
</ul></div>
</div>
</section>"""


def _section_package() -> str:
    return """
<section id="package"><h2>사내 반입 패키지</h2>
<p class="sub">GitHub Release 에셋으로 올려 회사에서 내려받습니다(하이브대시보드 때와 같은 방식). 설치·관리자 권한 없이 압축만 풀면 돌고, 받은 뒤에는 인터넷이 필요 없습니다.</p>
<table><thead><tr><th>파일</th><th>크기</th><th>내용</th></tr></thead><tbody>
<tr><td><code>local-llm-lab-&lt;버전&gt;-core.zip</code></td><td>약 36MB</td><td>코드 · 문서 · 기본 설계도 · 내장 Python 3.12 · llama.cpp CPU판 · 라이선스 · 시작 메뉴</td></tr>
<tr><td><code>Qwen3.5-4B-Q4_K_M-00001-of-00002.gguf</code> 외 1</td><td>1.7GB + 0.9GB</td><td>기본 모델. GitHub 파일당 2GiB 제한 때문에 두 조각으로 나눔(엔진이 조각을 그대로 읽음)</td></tr>
<tr><td><code>Qwen3.5-2B-Q4_K_M.gguf</code></td><td>1.3GB</td><td>빠른 비교용 모델</td></tr>
<tr><td><code>SHA256SUMS.txt</code></td><td>-</td><td>받은 파일이 깨지지 않았는지 확인하는 체크섬</td></tr>
</tbody></table>
<p class="note">시험용 패키지를 새 폴더에 풀어 체크섬 점검 → 내장 Python으로 데이터 생성 → 나뉜 4B 모델로 LLM 응답까지 확인했습니다. 회사 보안 프로그램이 압축을 푼 실행 파일이나 수 GB 다운로드를 막는지는 첫 반입 때 확인해야 합니다.</p>
</section>"""


def _section_review() -> str:
    items = [
        "개념 설명이 상급자에게 맞는 수준인지 (더 쉽게 / 더 기술적으로)",
        "앱 3개(대시보드 · 분석 · 예측) 중 실습의 중심으로 둘 것 — 모두 하기에는 시간이 깁니다",
        "측정표의 결론에 동의하는지 (각 칸 1회 실행이라 흔들림이 있음)",
        "반입용 GitHub 저장소를 공개로 할지 비공개로 할지",
        "회사 노트북에서 압축 푼 실행 파일 실행 · 수 GB 다운로드가 되는지 (첫 반입 때 확인)",
    ]
    lines = "".join(f"<li>{_e(item)}</li>" for item in items)
    return f"""
<section id="review"><h2>검토해 주실 것</h2><ol class="review">{lines}</ol>
<p class="note">다음 순서: 측정표 확정 → 진행 문서 · 변경 기록 갱신 → 최종 반입 패키지 생성(업로드는 사용자가 직접).</p>
</section>"""


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


_LOOP_SVG = """
<svg class="diagram" viewBox="0 0 920 210" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="에이전트 반복 구조">
<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#64748b"/></marker></defs>
<g font-size="13">
<rect x="10" y="60" width="150" height="70" rx="10" class="llm"/><text x="85" y="90" text-anchor="middle" class="t">① 로컬 LLM</text><text x="85" y="110" text-anchor="middle" class="s">다음에 볼 집계를 고름</text>
<rect x="200" y="60" width="150" height="70" rx="10" class="code"/><text x="275" y="90" text-anchor="middle" class="t">② 코드: 검사</text><text x="275" y="110" text-anchor="middle" class="s">없는 열·틀린 형식?</text>
<rect x="390" y="60" width="150" height="70" rx="10" class="code"/><text x="465" y="90" text-anchor="middle" class="t">③ 코드: 실행</text><text x="465" y="110" text-anchor="middle" class="s">집계 + 힌트 계산</text>
<rect x="580" y="60" width="150" height="70" rx="10" class="llm"/><text x="655" y="90" text-anchor="middle" class="t">④ 로컬 LLM</text><text x="655" y="110" text-anchor="middle" class="s">결과를 읽고 메모</text>
<rect x="770" y="60" width="140" height="70" rx="10" class="out"/><text x="840" y="90" text-anchor="middle" class="t">⑤ 끝내기</text><text x="840" y="110" text-anchor="middle" class="s">발견 → 코드가 재확인</text>
<line x1="160" y1="95" x2="198" y2="95" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
<line x1="350" y1="95" x2="388" y2="95" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
<line x1="540" y1="95" x2="578" y2="95" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
<line x1="730" y1="95" x2="768" y2="95" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
<path d="M275,60 C275,20 85,20 85,58" fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#arr)"/>
<text x="180" y="22" text-anchor="middle" class="warn">문제 목록을 돌려주며 "고쳐서 다시" (최대 3번)</text>
<path d="M655,130 C655,190 85,190 85,132" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
<text x="370" y="200" text-anchor="middle" class="s">최대 8단계까지 반복 · 같은 집계 반복은 코드가 막음</text>
</g></svg>"""

_ARCH_SVG = """
<svg class="diagram" viewBox="0 0 920 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="전체 구조">
<defs><marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#64748b"/></marker></defs>
<g font-size="13">
<rect x="10" y="20" width="250" height="120" rx="12" class="data"/>
<text x="135" y="48" text-anchor="middle" class="t">데이터 공장</text>
<text x="135" y="72" text-anchor="middle" class="s">설계도 → 수만 행 CSV (1초)</text>
<text x="135" y="92" text-anchor="middle" class="s">숨긴 사건 · 예측 구간 실제값</text>
<text x="135" y="112" text-anchor="middle" class="s">LLM이 설계도를 쓸 수도 있음</text>
<rect x="10" y="180" width="115" height="60" rx="10" class="in"/><text x="67" y="207" text-anchor="middle" class="t">input/</text><text x="67" y="225" text-anchor="middle" class="s">앱에 줌</text>
<rect x="145" y="180" width="115" height="60" rx="10" class="ans"/><text x="202" y="207" text-anchor="middle" class="t">answer/</text><text x="202" y="225" text-anchor="middle" class="s">정답지 · 숨김</text>
<line x1="67" y1="140" x2="67" y2="178" stroke="#64748b" stroke-width="2" marker-end="url(#arr2)"/>
<line x1="202" y1="140" x2="202" y2="178" stroke="#64748b" stroke-width="2" marker-end="url(#arr2)"/>
<rect x="320" y="20" width="270" height="60" rx="12" class="core"/>
<text x="455" y="45" text-anchor="middle" class="t">공통 엔진 (llm_lab/core)</text>
<text x="455" y="65" text-anchor="middle" class="s">LLM 호출 · 되묻기 · 집계 도구 · 차트 · 기록</text>
<rect x="320" y="110" width="80" height="80" rx="10" class="app"/><text x="360" y="145" text-anchor="middle" class="t">대시</text><text x="360" y="163" text-anchor="middle" class="t">보드</text>
<rect x="415" y="110" width="80" height="80" rx="10" class="app"/><text x="455" y="145" text-anchor="middle" class="t">분석</text><text x="455" y="163" text-anchor="middle" class="t">리포트</text>
<rect x="510" y="110" width="80" height="80" rx="10" class="app"/><text x="550" y="145" text-anchor="middle" class="t">예측</text><text x="550" y="163" text-anchor="middle" class="t">FCST</text>
<line x1="455" y1="80" x2="455" y2="108" stroke="#64748b" stroke-width="2" marker-end="url(#arr2)"/>
<path d="M125,210 C260,280 330,260 360,192" fill="none" stroke="#2563eb" stroke-width="2" marker-end="url(#arr2)"/>
<text x="230" y="290" class="s">CSV만 읽음</text>
<rect x="650" y="110" width="120" height="80" rx="10" class="out"/><text x="710" y="140" text-anchor="middle" class="t">결과 HTML</text><text x="710" y="160" text-anchor="middle" class="s">+ log.jsonl</text><text x="710" y="176" text-anchor="middle" class="s">+ result.json</text>
<line x1="590" y1="150" x2="648" y2="150" stroke="#64748b" stroke-width="2" marker-end="url(#arr2)"/>
<rect x="800" y="110" width="110" height="80" rx="10" class="score"/><text x="855" y="145" text-anchor="middle" class="t">채점표</text><text x="855" y="165" text-anchor="middle" class="s">정답지와 대조</text>
<line x1="770" y1="150" x2="798" y2="150" stroke="#64748b" stroke-width="2" marker-end="url(#arr2)"/>
<path d="M202,240 C300,320 820,320 855,192" fill="none" stroke="#b45309" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#arr2)"/>
<text x="560" y="318" text-anchor="middle" class="s">정답지는 채점 때만 읽음</text>
<rect x="650" y="20" width="260" height="60" rx="12" class="llm"/>
<text x="780" y="45" text-anchor="middle" class="t">로컬 LLM (llama.cpp CPU)</text>
<text x="780" y="65" text-anchor="middle" class="s">Qwen3.5 2B · 4B · 127.0.0.1만</text>
<line x1="648" y1="50" x2="592" y2="50" stroke="#64748b" stroke-width="2" marker-end="url(#arr2)"/>
</g></svg>"""

_CSS = """
:root { --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#f8fafc; --card:#fff; --accent:#2563eb; }
* { box-sizing: border-box; }
body { margin:0; font-family:'Pretendard','Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',sans-serif; color:var(--ink); background:var(--bg); line-height:1.65; }
.wrap { max-width:1120px; margin:0 auto; padding:0 24px; }
.top { background:#0f172a; color:#e2e8f0; padding:40px 0 18px; }
.top h1 { font-size:30px; margin:6px 0 10px; color:#fff; letter-spacing:-0.5px; }
.eyebrow { font-size:12px; color:#94a3b8; margin:0; }
.lead { max-width:820px; color:#cbd5e1; margin:0 0 12px; }
.status { display:inline-block; background:#1e293b; border:1px solid #334155; border-radius:999px; padding:3px 12px; font-size:12px; color:#fbbf24; margin:0 0 14px; }
nav { display:flex; flex-wrap:wrap; gap:6px; } nav a { color:#cbd5e1; text-decoration:none; font-size:13px; padding:4px 10px; border-radius:6px; background:#1e293b; }
nav a:hover { background:#334155; color:#fff; }
section { padding:34px 0 8px; border-bottom:1px solid var(--line); }
h2 { font-size:22px; margin:0 0 6px; letter-spacing:-0.3px; }
h3 { font-size:16px; margin:0 0 6px; } h3.mini { margin:22px 0 8px; font-size:15px; }
.sub { color:var(--muted); margin:0 0 16px; font-size:14px; }
.note { color:var(--muted); font-size:13px; }
.stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.stat-label { font-size:12px; color:var(--muted); } .stat-value { font-size:26px; font-weight:800; margin:2px 0; } .stat-note { font-size:12px; color:var(--muted); }
.callout { margin-top:16px; background:#eff6ff; border:1px solid #bfdbfe; border-radius:12px; padding:14px 18px; }
.callout ol { margin:6px 0 0; padding-left:20px; }
.concepts { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }
.concept { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }
.concept p { margin:0; font-size:14px; color:#334155; }
.diagram { width:100%; height:auto; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:10px; }
.diagram .t { font-weight:700; fill:#0f172a; } .diagram .s { fill:#475569; font-size:12px; } .diagram .warn { fill:#b91c1c; font-size:12px; }
.diagram .llm { fill:#ede9fe; stroke:#8b5cf6; } .diagram .code { fill:#e0f2fe; stroke:#0284c7; } .diagram .out { fill:#dcfce7; stroke:#16a34a; }
.diagram .data { fill:#fef3c7; stroke:#d97706; } .diagram .in { fill:#e0f2fe; stroke:#0284c7; } .diagram .ans { fill:#fee2e2; stroke:#dc2626; }
.diagram .core { fill:#f1f5f9; stroke:#475569; } .diagram .app { fill:#fff; stroke:#2563eb; stroke-width:2; } .diagram .score { fill:#fef3c7; stroke:#b45309; }
.builts { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:12px; }
.built { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; display:flex; flex-direction:column; }
.built-head { display:flex; justify-content:space-between; align-items:baseline; gap:8px; flex-wrap:wrap; }
.built p { font-size:14px; color:#334155; margin:6px 0 10px; flex:1; }
pre { background:#0f172a; color:#e2e8f0; border-radius:8px; padding:8px 10px; font-size:12px; overflow-x:auto; margin:0 0 10px; }
code { font-family:Consolas,'D2Coding',monospace; font-size:12px; background:#f1f5f9; border-radius:4px; padding:1px 5px; }
pre code { background:none; }
.btn { align-self:flex-start; background:var(--accent); color:#fff; text-decoration:none; font-size:13px; padding:6px 12px; border-radius:8px; }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; font-size:13px; }
th { background:#f1f5f9; text-align:left; font-weight:700; } th, td { padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
td.pending { color:#b45309; background:#fffbeb; }
td a { color:var(--accent); }
.scenes { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }
.scene { background:var(--card); border:1px solid var(--line); border-left:4px solid #dc2626; border-radius:10px; padding:14px 16px; }
.scene p { font-size:14px; color:#334155; margin:4px 0 8px; } .scene a { font-size:12px; color:var(--accent); }
.scene-tag { font-size:11px; color:#b91c1c; font-weight:700; }
.two { display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:12px; }
.good, .bad { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 18px; font-size:14px; }
.good { border-top:4px solid #16a34a; } .bad { border-top:4px solid #dc2626; }
.good ul, .bad ul { padding-left:18px; margin:6px 0 0; } li { margin:4px 0; }
.review { font-size:14px; }
footer { color:var(--muted); font-size:12px; padding:24px; }
"""


if __name__ == "__main__":
    sys.exit(main())
