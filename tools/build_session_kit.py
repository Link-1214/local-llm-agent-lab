"""
Local LLM Lab - 진행 자료 묶음(session kit) 만들기

역할:
- 진행자가 상급자와 실습할 때 쓰는 자료를 ZIP 하나로 묶어 dist/<버전>/에 만든다.
  진행 화면(HTML·PDF), 진행자용 PDF, 붙여 넣을 지시문(txt·md), 결과 보고 슬라이드, 진행 대본, 따라하기, 측정 문서.
- 맨 앞에 목차 파일(00_README.md)을 넣어 무엇을 언제 쓰는지 알려 준다.

주의:
- 결과 보고 슬라이드는 guide/RESULTS_DECK.*(측정 18칸·VOC 200건 기준으로 고정한 사본)을 쓴다.
  slides/deck.*는 실행할 때마다 최신 실행으로 바뀌므로 묶음에 직접 쓰지 않는다.

쓰는 법: `python tools/build_session_kit.py --version 0.1.0`
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT_FOLDER = "LocalLLMLab_SessionKit"
KIT_FILES = (
    ("guide/SESSION_FLOW.html", "00_FLOW.html"),
    ("guide/SESSION_DECK.html", "01_SESSION_DECK.html"),
    ("guide/SESSION_DECK.pdf", "01_SESSION_DECK.pdf"),
    ("guide/TALK_SCRIPT.html", "02_TALK_SCRIPT.html"),
    ("guide/TALK_SCRIPT.pdf", "02_TALK_SCRIPT.pdf"),
    ("guide/SESSION_DECK_NOTES.pdf", "02_SESSION_DECK_NOTES.pdf"),
    ("guide/SESSION_PROMPTS.txt", "03_SESSION_PROMPTS.txt"),
    ("guide/SESSION_PROMPTS.md", "03_SESSION_PROMPTS.md"),
    ("guide/RESULTS_DECK.pdf", "04_RESULTS_DECK.pdf"),
    ("guide/RESULTS_DECK.html", "04_RESULTS_DECK.html"),
    ("guide/PLAYBOOK.md", "05_PLAYBOOK.md"),
    ("guide/README.md", "06_GUIDE_STEPS.md"),
    ("docs/measurements/05_scoreboard.md", "07_SCOREBOARD.md"),
    ("docs/measurements/06_voc_router.md", "07_VOC_ROUTER.md"),
    ("docs/measurements/00_speed.md", "07_SPEED.md"),
)
INDEX_TEXT = """# 로컬 LLM 실습 진행 자료

상급자와 함께 실습할 때 쓰는 자료 묶음입니다. 실습 프로그램 자체는 설치 파일(`LocalLLMLab-<버전>-*-setup.exe`)로 따로 설치합니다.

| 파일 | 언제 | 누가 보나 |
|---|---|---|
| `00_FLOW.html` | **진행 순서도.** 무엇을 어떤 순서로 하고, 막히면 어떻게 하는지 한 장으로 | 진행자 |
| `01_SESSION_DECK.html` | **실습 당일 화면 공유.** 브라우저로 열고 ←/→로 넘김, N 키로 진행자 메모 켜기·끄기, F11 전체 화면 | 함께 |
| `01_SESSION_DECK.pdf` | 같은 진행 화면의 PDF(진행자 메모 없음) | 함께 |
| `02_TALK_SCRIPT.html` / `.pdf` | **진행 대본.** 진행 화면 16장마다 그대로 읽을 말, 상급자가 할 일, 확인 기준, 진행자가 뒤에서 할 일, 예상 질문 | 진행자 |
| `02_SESSION_DECK_NOTES.pdf` | 진행 화면 + 장마다 진행자가 뒤에서 할 일·받아 적을 칸. 휴대폰이나 두 번째 화면에 | 진행자 |
| `03_SESSION_PROMPTS.txt` | **상급자에게 보낼 지시문 파일.** 메모장으로 열어 점선 사이 글을 복사해 AI 도구에 붙여 넣음 | 상급자 |
| `03_SESSION_PROMPTS.md` | 같은 지시문(마크다운). GitHub에서는 상자마다 복사 버튼이 있음 | 상급자 |
| `04_RESULTS_DECK.pdf` / `.html` | 측정 결과 보고 슬라이드 18장(집 PC, 측정 18칸·VOC 200건). 결과를 보여 줄 때 | 함께 |
| `05_PLAYBOOK.md` | (이전판, 참고) 결과 보고 슬라이드 기준의 긴 진행 대본. 사후 요약 메일 양식은 6장 | 진행자 |
| `06_GUIDE_STEPS.md` | 따라하기 0~8단계 전체(앱별 지시문 포함) | 진행자·상급자 |
| `07_*.md` | 측정 문서: 측정표, VOC·라우터, 속도 | 참고 |

## 당일 순서 (진행 화면 16장 기준)

1. 1~3장: 오늘의 질문과 개념(토큰, 에이전트, 역할 나누기)
2. 4~6장: 맛보기 — 메뉴 9(점검) → 1 → a(데이터) → 10(VOC 20건) → 8(채점표)
3. 7장: 상급자에게 `03_SESSION_PROMPTS.txt` 전달, AI 도구에서 `LocalLLMLab` 폴더 열기, 지시문 0
4. 8~12장: 지시문 1~4로 직접 만들기, 12장에서 자유 지시
5. 13~15장: 같은 20건을 Claude와 비교하고 정리

## 알아 둘 점

- 숫자는 집 PC에서 각각 한 번 돌린 값입니다. 회사 노트북은 더 느릴 수 있습니다.
- 클라우드 비용은 실제로 부르지 않고 계산한 추정입니다.
- 데이터는 전부 합성(가짜) 데이터입니다.
- `04_RESULTS_DECK.html`의 "결과 열기" 링크는 만든 PC의 실행 폴더를 가리켜 다른 PC에서는 열리지 않습니다. 숫자는 슬라이드 안에 들어 있습니다.
"""


def main() -> int:
    """Bundle session materials into dist/<version>/LocalLLMLab-<version>-session-kit.zip."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    arguments = parser.parse_args()

    missing = [source for source, _ in KIT_FILES if not (PROJECT_ROOT / source).exists()]
    if missing:
        print("빠진 파일이 있어 묶지 않았습니다: " + ", ".join(missing))
        return 2
    out_dir = PROJECT_ROOT / "dist" / arguments.version
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"LocalLLMLab-{arguments.version}-session-kit.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(f"{ROOT_FOLDER}/00_README.md", INDEX_TEXT)
        for source, name in KIT_FILES:
            archive.write(PROJECT_ROOT / source, f"{ROOT_FOLDER}/{name}")
    print(f"{zip_path.name}  {zip_path.stat().st_size / 1024**2:.1f} MB, 파일 {len(KIT_FILES) + 1}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
