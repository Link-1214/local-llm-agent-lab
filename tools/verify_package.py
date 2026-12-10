"""
Local LLM Lab - 반입 패키지 점검

역할:
- runtime/models/SHA256SUMS.txt에 적힌 모델 파일이 모두 있고 체크섬이 맞는지 본다.
- 엔진(llama-server.exe)과 내장 Python이 제자리에 있는지 본다.
- 내려받는 중 깨진 파일, 빠진 조각, 엉뚱한 폴더에 넣은 경우를 사람이 알아볼 문장으로 알려 준다.

쓰는 법: start.bat 메뉴 9번, 또는 `python tools/verify_package.py`
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = Path(os.environ.get("LLM_LAB_RUNTIME", PROJECT_ROOT / "runtime"))
CHUNK_BYTES = 8 * 1024 * 1024


def main() -> int:
    """Check runtime files and model checksums; return 0 when everything is in place."""
    problems: list[str] = []
    servers = sorted((RUNTIME_DIR / "llama").glob("*/llama-server.exe"))
    print(f"엔진: {servers[-1].relative_to(PROJECT_ROOT) if servers else '없음'}")
    if not servers:
        problems.append("runtime/llama/<버전>/llama-server.exe가 없습니다. core ZIP을 다시 풀어 주세요.")
    print(f"내장 Python: {'있음' if (RUNTIME_DIR / 'python' / 'python.exe').exists() else '없음(시스템 Python 사용)'}")

    sums_path = RUNTIME_DIR / "models" / "SHA256SUMS.txt"
    if not sums_path.exists():
        problems.append("runtime/models/SHA256SUMS.txt가 없습니다. core ZIP을 다시 풀어 주세요.")
    else:
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected_hash, file_name = line.split(maxsplit=1)
            model_path = RUNTIME_DIR / "models" / file_name.strip().lstrip("*")
            if not model_path.exists():
                print(f"  없음  {model_path.name}")
                problems.append(f"{model_path.name}이 runtime/models에 없습니다(이 모델을 쓰지 않으면 무시해도 됩니다).")
                continue
            print(f"  확인 중 {model_path.name} ({model_path.stat().st_size / 1024**3:.2f}GB) ...", end="", flush=True)
            actual_hash = _sha256(model_path)
            ok = actual_hash == expected_hash
            print(" 맞음" if ok else " 틀림")
            if not ok:
                problems.append(f"{model_path.name}의 체크섬이 다릅니다. 다시 내려받아 주세요.")

    if problems:
        print("\n확인할 것:")
        for problem in problems:
            print(f" - {problem}")
        return 1
    print("\n모두 정상입니다. 메뉴로 돌아가 실습을 시작하세요.")
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
