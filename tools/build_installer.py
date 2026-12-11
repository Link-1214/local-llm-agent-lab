"""
Local LLM Lab - 설치 파일(이노셋업) 만들기

역할:
- dist/<버전>/의 판별 ZIP(learner, creator)을 풀어, 판마다 Windows 설치 파일 하나를 만든다.
  - 설치 파일 안에는 실습 패키지(코드·문서·내장 Python·llama.cpp)가 들어 있다.
  - AI 모델(.gguf)은 크기 때문에 설치 중 GitHub Release에서 내려받고, SHA-256으로 확인한다.
- 결과: dist/<버전>/LocalLLMLab-<버전>-<판>-setup.exe

중요 정책:
- 관리자 권한 없이 사용자 폴더(%USERPROFILE%\\LocalLLMLab)에 설치한다(PrivilegesRequired=lowest).
- 모델 주소와 체크섬은 같은 폴더의 SHA256SUMS.txt에서 읽는다. 패키지를 다시 만들면 이 스크립트도 다시 돌린다.
- 이노셋업(ISCC.exe)은 사용자 PC에 설치된 것을 쓴다. 없으면 만들지 않고 알린다.

쓰는 법: `python tools/build_package.py --version 0.1.0` 다음에 `python tools/build_installer.py --version 0.1.0`
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_BASE_URL = "https://github.com/Link-1214/local-llm-agent-lab/releases/download/v{version}/"
ISCC_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
    Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
)
EDITION_LABELS = {"learner": "실습자용", "creator": "제작자·진행자용"}
MODEL_COMPONENTS = {"2B": ("model2b", "AI 모델 2B (빠름, 덜 정확)"), "4B": ("model4b", "AI 모델 4B (기본)")}


def main() -> int:
    """Build one Inno Setup installer per package edition."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    arguments = parser.parse_args()

    iscc = next((path for path in ISCC_CANDIDATES if path.exists()), None)
    if iscc is None:
        print("이노셋업(ISCC.exe)을 찾지 못했습니다. Inno Setup 6을 설치한 뒤 다시 실행하세요.")
        return 2
    dist_dir = PROJECT_ROOT / "dist" / arguments.version
    sums_path = dist_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        print(f"{sums_path}가 없습니다. 먼저 build_package.py로 패키지를 만드세요.")
        return 2
    checksums = _read_checksums(sums_path)
    models = {name: (checksum, (dist_dir / name).stat().st_size) for name, checksum in checksums.items() if name.endswith(".gguf")}

    stage_root = dist_dir / "_installer_stage"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    for edition, label in EDITION_LABELS.items():
        zip_path = dist_dir / f"local-llm-lab-{arguments.version}-{edition}.zip"
        stage_dir = stage_root / edition
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(stage_dir)
        script_path = stage_root / f"{edition}.iss"
        script_path.write_text(
            _script(version=arguments.version, edition=edition, label=label, source_dir=stage_dir / "LocalLLMLab", output_dir=dist_dir, models=models),
            encoding="utf-8-sig",
        )
        completed = subprocess.run([str(iscc), "/Q", str(script_path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            print(completed.stdout[-3000:], completed.stderr[-3000:])
            return completed.returncode
        output = dist_dir / f"LocalLLMLab-{arguments.version}-{edition}-setup.exe"
        print(f"  {output.name:<45} {output.stat().st_size / 1024**2:>7,.1f} MB")
    shutil.rmtree(stage_root)
    return 0


def _script(*, version: str, edition: str, label: str, source_dir: Path, output_dir: Path, models: dict[str, tuple[str, int]]) -> str:
    base_url = RELEASE_BASE_URL.format(version=version)
    total_by_size = {size: sum(model_size for name, (_, model_size) in models.items() if size in name) for size in MODEL_COMPONENTS}
    components = "\n".join(
        f'Name: "{component}"; Description: "{description} — 약 {total_by_size[size] / 1024**3:.1f}GB 받기"; Types: {"full small" if size == "2B" else "full"}'
        for size, (component, description) in MODEL_COMPONENTS.items()
    )
    model_files = "\n".join(
        f'Source: "{base_url}{name}"; DestName: "{name}"; DestDir: "{{app}}\\runtime\\models"; '
        f'Hash: "{checksum}"; ExternalSize: {size}; Components: {MODEL_COMPONENTS[_model_size(name)][0]}; '
        "Flags: external download ignoreversion"
        for name, (checksum, size) in sorted(models.items())
    )
    playbook_icon = (
        'Name: "{group}\\진행 대본 (PLAYBOOK)"; Filename: "{app}\\guide\\PLAYBOOK.md"' if edition == "creator" else ""
    )
    return f"""; 자동 생성 파일 (tools/build_installer.py). 직접 고치지 말고 생성기를 고치세요.
[Setup]
AppId={{{{6F1C2A57-LOCAL-LLM-LAB-{edition.upper()}}}}}
AppName=로컬 LLM 실습 ({label})
AppVersion={version}
AppPublisher=local-llm-agent-lab
AppPublisherURL=https://github.com/Link-1214/local-llm-agent-lab
DefaultDirName={{%USERPROFILE}}\\LocalLLMLab
DefaultGroupName=로컬 LLM 실습
PrivilegesRequired=lowest
UsedUserAreasWarning=no
DisableProgramGroupPage=yes
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
OutputDir={output_dir}
OutputBaseFilename=LocalLLMLab-{version}-{edition}-setup
UninstallDisplayName=로컬 LLM 실습 ({label}) {version}
ShowLanguageDialog=no

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\\Korean.isl"

[Messages]
korean.WelcomeLabel2=GPU 없는 노트북에서 로컬 LLM 에이전트를 돌려 보는 실습 패키지({label})를 설치합니다.%n%n관리자 권한이 필요 없습니다. AI 모델은 설치 중 인터넷에서 내려받습니다(최대 약 3.8GB). 데이터는 모두 합성 데이터입니다.

[Types]
Name: "full"; Description: "2B + 4B 모델 모두 (권장)"
Name: "small"; Description: "2B 모델만 (받는 양이 적음)"
Name: "custom"; Description: "직접 고르기"; Flags: iscustom

[Components]
Name: "core"; Description: "실습 패키지 (코드·내장 Python·엔진)"; Types: full small custom; Flags: fixed
{components}

[Tasks]
Name: "desktopicon"; Description: "바탕화면에 '로컬 LLM 실습' 바로가기 만들기"

[Files]
Source: "{source_dir}\\*"; DestDir: "{{app}}"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
{model_files}

[Icons]
Name: "{{group}}\\로컬 LLM 실습 시작"; Filename: "{{app}}\\start.bat"; WorkingDir: "{{app}}"
Name: "{{group}}\\처음 읽기 (START_HERE)"; Filename: "{{app}}\\START_HERE.md"
{playbook_icon}
Name: "{{group}}\\실습 폴더 열기"; Filename: "{{app}}"
Name: "{{group}}\\제거"; Filename: "{{uninstallexe}}"
Name: "{{userdesktop}}\\로컬 LLM 실습"; Filename: "{{app}}\\start.bat"; WorkingDir: "{{app}}"; Tasks: desktopicon

[Run]
Filename: "{{app}}\\start.bat"; WorkingDir: "{{app}}"; Description: "지금 시작 메뉴 열기"; Flags: postinstall shellexec skipifsilent nowait

[UninstallDelete]
Type: filesandordirs; Name: "{{app}}\\data"
Type: filesandordirs; Name: "{{app}}\\runs"
Type: files; Name: "{{app}}\\docs\\overview.html"
Type: files; Name: "{{app}}\\slides\\deck.html"
Type: filesandordirs; Name: "{{app}}\\llm_lab\\__pycache__"
"""


def _model_size(name: str) -> str:
    return next(size for size in MODEL_COMPONENTS if f"-{size}-" in name)


def _read_checksums(path: Path) -> dict[str, str]:
    checksums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            checksum, name = line.split(maxsplit=1)
            checksums[name.strip().lstrip("*")] = checksum
    return checksums


if __name__ == "__main__":
    sys.exit(main())
