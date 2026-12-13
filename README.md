# 로컬 LLM 에이전트 실습 (Local LLM Agent Lab)

GPU 없는 업무용 Windows 노트북에서, **내 PC 안에서 도는 작은 AI(로컬 LLM)**로 동작하는 에이전트를 직접 돌려 보고 만들어 보는 실습입니다.
"AI 서비스에 쓰는 비용 중 얼마를 로컬로 옮길 수 있나"를 숫자로 확인하는 것이 목적입니다.

- 설치·관리자 권한 없이 압축만 풀면 돕니다. 받은 뒤에는 인터넷이 필요 없습니다.
- Python 표준 라이브러리만 씁니다. Python이 없어도 패키지 안의 Python으로 돕니다.
- 데이터는 모두 합성(가짜) 데이터입니다.

## 내려받기

**가장 쉬운 방법은 설치 파일입니다.** GitHub 가입 없이 링크를 눌러 받고 더블클릭하면, 설치 화면이 AI 모델 다운로드·체크섬 확인·폴더 준비까지 합니다(관리자 권한 불필요).

- 실습자용: [LocalLLMLab-0.1.0-learner-setup.exe](https://github.com/Link-1214/local-llm-agent-lab/releases/download/v0.1.0/LocalLLMLab-0.1.0-learner-setup.exe)
- 제작자·진행자용: [LocalLLMLab-0.1.0-creator-setup.exe](https://github.com/Link-1214/local-llm-agent-lab/releases/download/v0.1.0/LocalLLMLab-0.1.0-creator-setup.exe)

서명 없는 프로그램이라 Windows가 "PC 보호" 경고를 띄우면 "추가 정보 → 실행"을 누릅니다. 회사 보안 정책이 막으면 아래처럼 직접 받습니다.

**진행자용 자료 묶음:** [LocalLLMLab-0.1.0-session-kit.zip](https://github.com/Link-1214/local-llm-agent-lab/releases/download/v0.1.0/LocalLLMLab-0.1.0-session-kit.zip) — 화면 공유용 진행 화면, 상급자에게 보낼 지시문, 결과 보고 슬라이드, 진행 대본(목차: `00_README.md`).

직접 받으려면 [Releases](../../releases)에서 아래 파일을 받습니다.

| 파일 | 누구용 |
|---|---|
| `local-llm-lab-<버전>-learner.zip` | **실습자용.** 앱·데이터 공장·따라하기 |
| `local-llm-lab-<버전>-creator.zip` | **제작자·진행자용.** 실습자용 전부 + 진행 대본(`guide/PLAYBOOK.md`) |
| `Qwen3.5-2B-Q4_K_M.gguf` | 빠른 모델 (1.2GB) |
| `Qwen3.5-4B-Q4_K_M-0000N-of-00002.gguf` | 기본 모델 (두 조각, 모두 필요) |
| `SHA256SUMS.txt` | 체크섬 |

ZIP을 풀고 모델 파일을 `LocalLLMLab\runtime\models\`에 넣은 뒤 `start.bat`을 실행합니다. 자세한 절차는 압축 안의 `START_HERE.md`에 있습니다.

## 무엇이 들어 있나

| 구성 | 하는 일 |
|---|---|
| 데이터 공장 (`llm_lab/datagen`) | 설계도로 수만 행의 데이터와 정답지(숨긴 사건)를 1초 안에 만듦. LLM에게 설계도를 쓰게 할 수도 있음 |
| 공통 엔진 (`llm_lab/core`) | 로컬 LLM 실행·호출, 형식 강제, 판단 → 검사 → 되묻기 반복, 안전한 집계 도구, SVG 차트 |
| 대시보드 | 열 의미 추론 → KPI·차트 설계 → 검사·수정 → HTML |
| 분석 리포트 | 스스로 집계를 골라 가며 "평소와 다른 일"을 찾는 에이전트 |
| 예측(FCST) | 예측 방법 선택 → 과거로 검증 → 14일 예측. LLM이 숫자를 직접 맞힌 결과와 비교 |
| VOC 분류 + 하이브리드 라우터 | 작은 모델이 먼저 분류하고 애매한 것만 큰 모델·클라우드로 넘김. 로컬 처리 비율과 예상 비용 계산 |
| 채점·개요·슬라이드 (`tools/`) | 정답지와 대조한 측정표, 개요 페이지, 발표 슬라이드 생성 |
| 따라하기 (`guide/README.md`) | Claude·Devin 같은 AI 코딩 도구로 직접 만들어 보는 단계별 지시문 |

## 측정 결과 요약 (개발용 PC CPU, 각 1회 실행)

자세한 내용은 `docs/measurements/`에 있습니다. 업무용 노트북에서는 더 느릴 것으로 봅니다.

- **끝까지 돈다:** 앱 3개 × 데이터 3종 × 모델 2개, 18/18이 결과를 냈습니다. LLM은 판단만 하고 일은 코드가 하는 구조여서 가능했습니다.
- **정해진 목록에서 고르기는 잘 한다:** 쉬움·보통 데이터의 열 역할은 두 모델 모두 다 맞혔습니다.
- **스스로 찾아내는 일은 약하다:** 숨긴 사건 8개 중 분석 에이전트는 2개를 찾았습니다.
- **숫자 예측은 LLM에게 맡기면 안 된다:** LLM이 직접 쓴 예측 오차는 최대 29%였습니다.
- **하이브리드 라우터:** 문의 분류에서 로컬이 91.5%를 끝냈고, 로컬 처리분의 유형 정확도는 97.3%였습니다. 전부 클라우드로 보낼 때보다 예상 비용이 약 91% 적었습니다(클라우드는 실제로 부르지 않은 추정).

## 포함된 오픈소스

- Qwen3.5 모델: Apache-2.0
- llama.cpp: MIT, LLVM OpenMP
- Python: PSF License

라이선스 원문은 `licenses/`에 있습니다. 이 저장소 자체의 코드에는 아직 별도 라이선스를 정하지 않았습니다.
