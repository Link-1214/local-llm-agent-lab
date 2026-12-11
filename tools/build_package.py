"""
Local LLM Lab - 사내 반입 패키지 만들기 (D-009)

역할:
- GitHub Release에 올릴 파일들을 dist/<버전>/에 만든다.
  - `local-llm-lab-<버전>-creator.zip`: 제작자·진행자용. 코드·문서·기본 설계도·내장 Python·llama.cpp CPU판·라이선스·진행 대본
  - `local-llm-lab-<버전>-learner.zip`: 실습자용. 위에서 진행 대본(guide/PLAYBOOK.md)을 빼고 START_HERE의 진행자 절을 지운 판
  - 모델 파일: 2GiB에 가까운 모델은 llama-gguf-split으로 나눈 조각들(.gguf). 나머지는 그대로.
  - `SHA256SUMS.txt`: 올릴 파일 전부의 체크섬
  - `RELEASE_NOTES.md`: 릴리스 본문 초안(받는 쪽 절차 포함)
- core ZIP 안 runtime/models/SHA256SUMS.txt에 모델 파일 체크섬을 넣어, 받는 쪽이 메뉴 9번으로 점검하게 한다.

중요 정책:
- data/, runs/, runtime/_dl, blueprints/drafts, git·캐시 폴더는 넣지 않는다(실행 결과와 개인 흔적 제외).
- 실제 업로드와 사내 전달은 하지 않는다. 그것은 사용자가 한다.

쓰는 법: `python tools/build_package.py --version 0.1.0` (두 판을 함께 만든다)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
SPLIT_THRESHOLD_BYTES = 1_900 * 1024 * 1024
SPLIT_MAX_SIZE = "1800M"
INCLUDE_PATHS = ("llm_lab", "blueprints", "tools", "tests", "docs", "guide", "licenses", "start.bat", "START_HERE.md")
EXCLUDE_PARTS = {"__pycache__", "drafts", ".git", ".claude"}
# 이 PC의 runs/를 가리키는 링크가 든 생성 페이지는 넣지 않는다. 받는 쪽은 메뉴 11번으로 다시 만든다.
EXCLUDE_FILES = {"docs/overview.html", "slides/deck.html"}
CHUNK_BYTES = 8 * 1024 * 1024
# 판별로 더 빼는 파일. 실습자용은 진행자 대본을 넣지 않는다.
EDITION_EXCLUDES = {"creator": set(), "learner": {"guide/PLAYBOOK.md"}}
FACILITATOR_HEADING = "## 3. 진행자라면"


def main() -> int:
    """Build release assets into dist/<version>/ and print their sizes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--models", nargs="*", default=None, help="모델 파일 이름 일부(예: 4B). 생략하면 전부")
    arguments = parser.parse_args()

    out_dir = PROJECT_ROOT / "dist" / arguments.version
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    model_assets = _build_model_assets(out_dir, arguments.models)
    edition_zips = [_build_core_zip(out_dir, arguments.version, model_assets, edition=edition) for edition in EDITION_EXCLUDES]
    assets = [*edition_zips, *model_assets]
    sums_text = "".join(f"{_sha256(path)}  {path.name}\n" for path in assets)
    (out_dir / "SHA256SUMS.txt").write_text(sums_text, encoding="utf-8")
    (out_dir / "RELEASE_NOTES.md").write_text(_release_notes(arguments.version, assets), encoding="utf-8")

    print(f"패키지: {out_dir}")
    for path in assets:
        print(f"  {path.name:<55} {path.stat().st_size / 1024**2:>9,.1f} MB")
    return 0


def _build_model_assets(out_dir: Path, hints: list[str] | None) -> list[Path]:
    models = sorted((RUNTIME_DIR / "models").glob("*.gguf"))
    if hints:
        models = [path for path in models if any(hint.lower() in path.name.lower() for hint in hints)]
    split_tool = sorted((RUNTIME_DIR / "llama").glob("*/llama-gguf-split.exe"))[-1]
    assets: list[Path] = []
    for model_path in models:
        if "-of-" in model_path.name:
            continue
        if model_path.stat().st_size > SPLIT_THRESHOLD_BYTES:
            prefix = out_dir / model_path.stem
            subprocess.run(
                [str(split_tool), "--split", "--split-max-size", SPLIT_MAX_SIZE, str(model_path), str(prefix)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            assets.extend(sorted(out_dir.glob(f"{model_path.stem}-*-of-*.gguf")))
        else:
            target = out_dir / model_path.name
            try:
                os.link(model_path, target)
            except OSError:
                shutil.copy2(model_path, target)
            assets.append(target)
    return assets


def _build_core_zip(out_dir: Path, version: str, model_assets: list[Path], *, edition: str) -> Path:
    zip_path = out_dir / f"local-llm-lab-{version}-{edition}.zip"
    root_name = "LocalLLMLab"
    commit = _git_commit()
    version_text = f"version={version}\nedition={edition}\nsource_commit={commit}\nbuilt={time.strftime('%Y-%m-%d %H:%M')}\n"
    excluded_files = EXCLUDE_FILES | EDITION_EXCLUDES[edition]
    model_sums = "".join(f"{_sha256(path)}  {path.name}\n" for path in model_assets)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in INCLUDE_PATHS:
            source = PROJECT_ROOT / relative
            if relative == "START_HERE.md" and edition == "learner":
                archive.writestr(f"{root_name}/{relative}", _learner_start_here(source.read_text(encoding="utf-8")))
            elif source.is_file():
                archive.write(source, f"{root_name}/{relative}")
            elif source.is_dir():
                for path in sorted(source.rglob("*")):
                    relative_path = path.relative_to(PROJECT_ROOT)
                    if path.is_file() and not EXCLUDE_PARTS & set(relative_path.parts) and relative_path.as_posix() not in excluded_files:
                        archive.write(path, f"{root_name}/{path.relative_to(PROJECT_ROOT).as_posix()}")
        for runtime_part in ("python", "llama"):
            for path in sorted((RUNTIME_DIR / runtime_part).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, f"{root_name}/runtime/{path.relative_to(RUNTIME_DIR).as_posix()}")
        archive.writestr(f"{root_name}/runtime/models/SHA256SUMS.txt", model_sums)
        archive.writestr(f"{root_name}/runtime/models/여기에_모델_파일을_넣으세요.txt", _model_readme(model_assets))
        archive.writestr(f"{root_name}/PACKAGE_VERSION.txt", version_text)
    return zip_path


def _learner_start_here(text: str) -> str:
    """Return START_HERE without the facilitator section, with later sections renumbered."""
    if FACILITATOR_HEADING not in text:
        return text
    head, rest = text.split(FACILITATOR_HEADING, 1)
    following = rest[rest.index("\n## ") + 1 :] if "\n## " in rest else ""
    for number in range(4, 10):
        following = following.replace(f"## {number}. ", f"## {number - 1}. ", 1)
    following = following.replace("진행 대본(PLAYBOOK.md), ", "")
    return head + following


def _model_readme(model_assets: list[Path]) -> str:
    names = "\n".join(f"- {path.name}" for path in model_assets)
    return (
        "릴리스에서 받은 모델 파일(.gguf)을 이 폴더에 그대로 넣으세요. 나뉜 조각은 모두 함께 넣어야 합니다.\n"
        "이름을 바꾸지 마세요. 넣은 뒤 start.bat → 9번(패키지 점검)으로 확인합니다.\n\n" + names + "\n"
    )


def _release_notes(version: str, assets: list[Path]) -> str:
    rows = "\n".join(f"| `{path.name}` | {path.stat().st_size / 1024**2:,.0f} MB |" for path in assets)
    return f"""# 로컬 LLM 실습 패키지 {version}

GPU 없는 Windows 노트북에서 로컬 LLM 에이전트(데이터 공장, 대시보드, 분석, 예측, VOC 분류·하이브리드 라우터)를 돌려 보는 실습 패키지입니다.
설치와 관리자 권한이 필요 없고, 받은 뒤에는 인터넷 없이 동작합니다. 데이터는 모두 합성 데이터입니다.

| 파일 | 크기 |
|---|---|
{rows}

## 가장 쉬운 방법: 설치 파일 (GitHub 가입 불필요)
아래 링크를 눌러 받고 더블클릭하면, 설치 화면이 AI 모델 다운로드·체크섬 확인·폴더 준비까지 합니다. 관리자 권한이 필요 없습니다.
- 실습자용: https://github.com/Link-1214/local-llm-agent-lab/releases/download/v{version}/LocalLLMLab-{version}-learner-setup.exe
- 제작자·진행자용(진행 대본 포함): https://github.com/Link-1214/local-llm-agent-lab/releases/download/v{version}/LocalLLMLab-{version}-creator-setup.exe

서명 없는 프로그램이라 Windows가 "PC 보호" 경고를 띄우면 "추가 정보 → 실행"을 누릅니다. 회사 보안 정책이 막으면 아래 ZIP 방식을 쓰거나 보안 담당에게 확인하세요.

## 직접 받는 방법: ZIP + 모델

### 어느 ZIP을 받나
- **`...-learner.zip` (실습자용):** 실습만 하는 분. 앱·데이터 공장·따라하기(guide/README.md)가 들어 있습니다.
- **`...-creator.zip` (제작자·진행자용):** 실습을 준비하고 진행하는 분. 실습자용 전부 + 진행 대본(`guide\\PLAYBOOK.md`: 사전 준비, 분 단위 대본, 막혔을 때 대처, 예상 질문)
- 모델 파일은 두 판이 같이 씁니다.

## 받는 쪽 절차
1. ZIP 하나와 모델 파일을 한 폴더에 내려받습니다(모델은 쓰려는 것만 받아도 됩니다. 나뉜 조각은 전부).
2. ZIP을 풀면 `LocalLLMLab` 폴더가 생깁니다.
3. 모델 `.gguf` 파일을 `LocalLLMLab\\runtime\\models\\`로 옮깁니다.
4. `LocalLLMLab\\start.bat`을 실행 → 9번(패키지 점검) → 1번(데이터 만들기) → 4~6번·10번(앱) → 11번(개요·발표 슬라이드).

자세한 내용은 압축 안의 `START_HERE.md`를 보세요. 체크섬은 `SHA256SUMS.txt`에 있습니다.
"""


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout
        return completed.stdout.strip() + ("+uncommitted" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
