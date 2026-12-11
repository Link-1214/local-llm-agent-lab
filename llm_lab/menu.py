"""
Local LLM Lab - 시작 메뉴 (start.bat가 부른다)

역할:
- 데이터 만들기, 앱 실행, 속도 측정, 채점, 패키지 점검을 번호로 고르게 한다.
- 앱은 같은 Python으로 `python -m llm_lab.apps.<앱>`을 부른다. 메뉴는 고르고 부르기만 한다.
- 앱이 끝나면 새로 생긴 runs/ 폴더의 HTML을 브라우저로 연다.

주의:
- 회사 랩탑은 CPU만 쓰므로 4B 기준 한 번에 수 분이 걸릴 수 있다. 메뉴가 그 사실을 미리 알려 준다.
"""

from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
BLUEPRINT_DIR = PROJECT_ROOT / "blueprints"
MODEL_DIR = Path(os.environ.get("LLM_LAB_RUNTIME", PROJECT_ROOT / "runtime")) / "models"

APPS = {
    "4": ("dashboard", "대시보드 만들기"),
    "5": ("analyst", "분석 리포트"),
    "6": ("forecast", "예측 (FCST)"),
}


def main() -> int:
    """Show the menu until the user quits."""
    os.chdir(PROJECT_ROOT)
    while True:
        print(
            "\n===== 로컬 LLM 실습 메뉴 =====\n"
            " 1. 데이터 만들기 (기본 설계도)\n"
            " 2. 데이터 설계도를 LLM이 쓰기 (주제 입력)\n"
            " 3. LLM이 행을 직접 쓰는 시연 (50행)\n"
            " 4. 대시보드 만들기\n"
            " 5. 분석 리포트\n"
            " 6. 예측 (FCST)\n"
            " 7. 속도 측정 (모델별)\n"
            " 8. 채점표 만들기\n"
            " 9. 패키지 점검 (모델 파일 체크섬)\n"
            "10. VOC 분류 + 하이브리드 라우터 (2B → 4B → 클라우드 비용 계산)\n"
            "11. 개요 페이지 · 발표 슬라이드 다시 만들기 (지금까지 결과로)\n"
            " 0. 끝내기"
        )
        choice = input("번호: ").strip()
        if choice == "0":
            return 0
        if choice == "1":
            _make_preset_data()
        elif choice == "2":
            topic = input("어떤 데이터를 만들까요? (예: 물류센터 일별 출고) : ").strip()
            if topic:
                _run(["-m", "llm_lab.datagen", "draft", topic, "--model", _pick_model(), "--make"])
        elif choice == "3":
            _run(["-m", "llm_lab.datagen", "rowdemo", "--model", _pick_model()])
        elif choice in APPS:
            app_name, label = APPS[choice]
            dataset = _pick_dataset()
            if dataset:
                print(f"{label}: CPU에서 도는 로컬 LLM이라 몇 분 걸릴 수 있습니다. 진행 상황이 아래에 찍힙니다.")
                _run(["-m", f"llm_lab.apps.{app_name}", "--data", str(dataset), "--model", _pick_model()], open_result=True)
        elif choice == "7":
            _run(["tools/bench_speed.py", "--threads", "0", "4"])
        elif choice == "8":
            _run(["tools/scoreboard.py"], open_result=True)
        elif choice == "9":
            _run(["tools/verify_package.py"])
        elif choice == "10":
            _run_voc()
        elif choice == "11":
            _run(["tools/build_overview.py"])
            _run(["tools/build_slides.py", "--machine", "이 노트북 CPU"])
            for page in (PROJECT_ROOT / "docs" / "overview.html", PROJECT_ROOT / "slides" / "deck.html"):
                if page.exists():
                    print(f"열기: {page}")
                    webbrowser.open(page.resolve().as_uri())
        else:
            print("목록에 있는 번호를 입력해 주세요.")


def _run_voc() -> None:
    voc_dir = DATA_DIR / "voc_tickets"
    if not (voc_dir / "input").is_dir():
        print("VOC 데이터를 먼저 만듭니다.")
        _run(["-m", "llm_lab.datagen", "make", "blueprints/voc_tickets.json"])
    print(" 1. 단계 넘기기 (2B → 4B → 클라우드, 코드 규칙)  2. 전부 2B  3. 전부 4B")
    route = {"1": "cascade", "2": "local-2B", "3": "local-4B"}.get(input("경로 번호 (Enter = 1): ").strip() or "1", "cascade")
    limit = input("문의 몇 건? (Enter = 50, 4B는 1건에 약 4초 이상) : ").strip() or "50"
    if not limit.isdigit():
        print("숫자를 입력해 주세요.")
        return
    arguments = ["-m", "llm_lab.apps.voc", "--data", "data/voc_tickets", "--route", route, "--limit", limit]
    if route == "cascade":
        arguments += ["--signal", "rule"]
    _run(arguments, open_result=True)


def _make_preset_data() -> None:
    presets = sorted(BLUEPRINT_DIR.glob("*.json"))
    for index, path in enumerate(presets, start=1):
        print(f" {index}. {path.stem}")
    print(" a. 모두")
    choice = input("번호: ").strip().lower()
    selected = presets if choice == "a" else [presets[int(choice) - 1]] if choice.isdigit() and 0 < int(choice) <= len(presets) else []
    for path in selected:
        _run(["-m", "llm_lab.datagen", "make", str(path.relative_to(PROJECT_ROOT))])


def _pick_dataset() -> Path | None:
    datasets = sorted(path for path in DATA_DIR.glob("*") if (path / "input").is_dir())
    if not datasets:
        print("데이터가 없습니다. 먼저 1번으로 데이터를 만드세요.")
        return None
    for index, path in enumerate(datasets, start=1):
        print(f" {index}. {path.name}")
    choice = input("데이터 번호: ").strip()
    if choice.isdigit() and 0 < int(choice) <= len(datasets):
        return datasets[int(choice) - 1].relative_to(PROJECT_ROOT)
    print("번호를 다시 확인해 주세요.")
    return None


def _pick_model() -> str:
    models = sorted(path.name for path in MODEL_DIR.glob("*.gguf") if "-of-" not in path.name or "-00001-of-" in path.name)
    if not models:
        print("runtime/models에 모델이 없습니다. START_HERE.md의 모델 넣기 단계를 확인하세요.")
        return "4B"
    for index, name in enumerate(models, start=1):
        print(f" {index}. {name}")
    choice = input("모델 번호 (Enter = 4B): ").strip()
    if choice.isdigit() and 0 < int(choice) <= len(models):
        return models[int(choice) - 1].split("-Q")[0].split("Qwen3.5-")[-1]
    return "4B"


def _run(arguments: list[str], *, open_result: bool = False) -> None:
    before = set(RUNS_DIR.glob("*")) if RUNS_DIR.exists() else set()
    completed = subprocess.run([sys.executable, *arguments], cwd=PROJECT_ROOT)
    if completed.returncode not in (0, 1):
        print(f"(종료 코드 {completed.returncode}) 위 메시지를 확인하세요.")
    if not open_result:
        return
    created = sorted(set(RUNS_DIR.glob("*")) - before) if RUNS_DIR.exists() else []
    pages = [page for run_dir in created for page in sorted(run_dir.glob("*.html"))]
    if pages:
        print(f"결과: {pages[0]}")
        webbrowser.open(pages[0].resolve().as_uri())


if __name__ == "__main__":
    sys.exit(main())
