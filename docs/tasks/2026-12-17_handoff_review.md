# 외부 검토용 인계 문서 (2026-12-17 기준)

다른 AI(또는 사람)가 이 저장소의 작업을 처음부터 검토하고 확인할 수 있도록 정리한 문서입니다.
상태·결정의 정본은 `docs/tasks/2026-12-10_kickoff.md`(진행 상태)와 `docs/DECISIONS.md`(결정)이고, 이 문서는 그것들을 묶은 색인입니다. 내용이 서로 다르면 정본 문서가 맞습니다.

- **기준:** `main` `1790f49` (+ 이 문서 커밋), 커밋 27개(2026-12-10 23:59 ~ 2026-12-15 23:24)
- **작성:** Claude Code 세션(Opus 5.5), 2026-12-17

---

## 0. 검토자에게

- **읽는 순서**
  1. 이 문서
  2. `AGENTS.md`: 폴더 지침과 경계
  3. `docs/DECISIONS.md`: D-001~D-012, 열린 결정 O-1~O-8
  4. `docs/tasks/2026-12-10_kickoff.md`: 목표, 대상 환경, 구조, 단계, 상태
  5. `docs/measurements/`: 00(속도), 05(측정표 18칸), 06(VOC·라우터)
  6. `guide/`: 상급자용 따라하기와 진행 자료
- **쓰기 범위:** 검토 결과는 `docs/reviews/2026-12-xx_external_<주제>.md`로 남겨 주세요. 코드와 정본 문서는 고치지 않습니다. 고칠 일은 제안으로 적으면 사용자가 결정합니다.
- **지켜야 할 경계**
  - 원격 push, Release 수정·삭제는 하지 않습니다.
  - 모델·패키지 다운로드는 사용자 승인 없이 하지 않습니다.
  - 실제 클라우드(Claude API) 호출을 하지 않습니다(`--allow-cloud` 금지).
  - `data/*/answer/`는 채점 코드 외에는 읽지 않습니다(앱이 정답을 보면 측정이 무의미).
- **시험 실행:** `python -m unittest discover -s tests -t .` → 현재 `Ran 128 tests ... OK`(2026-12-17, 이 PC에서 직접 실행). 서버·모델 없이 가짜 LLM으로 도는 시험입니다.
- **실제 LLM으로 확인하려면:** 엔진과 모델이 `runtime/`에 있어야 합니다. git에는 없으며 이 PC에만 있습니다. 다른 PC라면 Release의 설치 파일이나 ZIP + 모델을 쓰세요.

## 1. 무엇을 왜 만들었나

| 항목 | 내용 |
|---|---|
| 배경 | 사용자 회사의 상급자가 "AI 서비스 비용 중 얼마를 로컬 LLM으로 옮길 수 있나"를 알고 싶어 함 |
| 사용자 요구 (2026-12-10) | ① 1시간 이상 걸려도 됨 ② 로컬 LLM 사용, 명확한 산출물, 단순 챗봇이 아닌 **조작하고 결과물을 내는 에이전트**, GPU 없는 노트북에서 **한계를 체감**하되 **실제로 작동** ③ 상급자가 **Claude·Devin으로 직접** 만들어 봄 |
| 대상 환경 | 업무용 노트북: Intel i7-1365U(저전력), RAM 32GB, Iris Xe 내장 그래픽(전용 VRAM 없음), Windows 11 Enterprise |
| 만든 것 | 실습 패키지 + 정답 구현(앱 4개 + 데이터 공장 + 공통 엔진) + 사내 반입 패키지(설치 파일) + 진행 자료(진행 화면·대본·지시문·순서도) |
| 원칙 | LLM은 판단만, 계산·검사·그리기는 코드(D-004) · Python 표준 라이브러리만(D-006) · 합성 데이터만 · 측정은 단독 실행으로(D-010) |

## 2. 저장소와 git 구성

### 2.1 이 프로젝트 저장소

| 항목 | 값 |
|---|---|
| 로컬 경로 | `C:\AI_Workspace\10_Local_LLM_Agent` |
| 저장소 형태 | 폴더 안의 **독립 git 저장소**. 워크스페이스 루트 저장소에서는 `.git/info/exclude`로 제외(로컬 설정, 커밋되지 않음) |
| 브랜치 | `main` 하나. 작업 브랜치·워크트리 없음 |
| 원격 | `origin` = https://github.com/Link-1214/local-llm-agent-lab (**공개**, 2026-12-11 사용자 요청으로 생성, D-012) |
| 커밋 작성자 | 모든 커밋 `Codex Local <codex-local@example.invalid>`(형제 폴더 저장소와 같은 로컬 설정) + 메시지 끝 `Co-Authored-By: Claude Opus 5.5` |
| 커밋 메시지 | 영어 Conventional Commits(`feat:`, `docs:`) |
| git에 없는 것(.gitignore) | `runtime/`(엔진·내장 Python·모델, 약 4GB), `data/`(생성 데이터), `runs/`(실행 기록), `dist/`(빌드 산출물), `docs/overview.html`, `slides/deck.*`(생성 페이지) |
| 작업 트리 | 깨끗함(이 문서 커밋 시점). 실행 기록 `runs/`에 단독 측정 18칸 + VOC + 기타 26개 폴더, `runs/_parallel_dev/`에 개발 중 동시 실행 기록 |

### 2.2 워크스페이스 루트 저장소(`C:\AI_Workspace`)에 남긴 것

- `README.md`, `CLAUDE_SESSIONS.md`(세션 표에 '로컬LLM에이전트' 행, 제목 '세션 8개'), `CHANGELOG.md`(2026-12-10 폴더 추가 항목)를 고쳤습니다.
- **루트에서는 커밋하지 않았습니다.** 루트 브랜치 `docs/claude-training-v2-followalong`에는 이 작업과 무관한 미커밋 변경이 원래 많아, 섞이지 않게 두었습니다. 이 세 파일의 변경만 따로 커밋할지는 사용자 결정 사항입니다.
- `.git/info/exclude`에 `/10_Local_LLM_Agent/` 한 줄을 더했습니다(로컬 전용).

### 2.3 GitHub Release `v0.1.0`

- https://github.com/Link-1214/local-llm-agent-lab/releases/tag/v0.1.0 (2026-12-11 게시, 로그인 없이 다운로드 가능 확인)
- **태그와 파일의 기준 커밋이 다릅니다(검토 포인트).** 태그 `v0.1.0` → `ff4ac34`(Release 생성 시점의 main)이고, 이후 같은 Release에 파일을 추가·교체했습니다.

| 파일 | 크기 | SHA-256(앞 16자) | 만든 기준 |
|---|---|---|---|
| `local-llm-lab-0.1.0-learner.zip` | 37,893,611 | `74c164f8d36c2d84` | 코드 `5ce9d8e` |
| `local-llm-lab-0.1.0-creator.zip` | 37,900,383 | `bdf3bab3080e0c2e` | 코드 `5ce9d8e` |
| `LocalLLMLab-0.1.0-learner-setup.exe` | 25,720,078 | `a8c1b5f7278aa10b` | 위 ZIP 내용 + `tools/build_installer.py`(`b73065d`) |
| `LocalLLMLab-0.1.0-creator-setup.exe` | 25,721,396 | `1ed191377debdfec` | 위와 같음 |
| `LocalLLMLab-0.1.0-session-kit.zip` | 1,897,480 | `eb1591d6959f2625` | 진행 자료, `1790f49` |
| `Qwen3.5-2B-Q4_K_M.gguf` | 1,280,835,840 | `aaf42c8b7c3cab2b` | unsloth GGUF 원본(체크섬 일치) |
| `Qwen3.5-4B-Q4_K_M-00001-of-00002.gguf` | 1,793,352,960 | `214e69c9c59f52a9` | 4B를 `llama-gguf-split`으로 2조각 |
| `Qwen3.5-4B-Q4_K_M-00002-of-00002.gguf` | 947,585,120 | `55aae5b8e3a7709c` | 위와 같음 |
| `SHA256SUMS.txt` | 797 | — | 위 8개 파일의 체크섬. 설치 파일·진행 자료 추가 때 다시 올림 |

- 전체 체크섬은 `dist/0.1.0/SHA256SUMS.txt`(git 제외, 이 PC)와 Release의 같은 파일에 있습니다. GitHub가 보여 주는 digest와 일치함을 확인했습니다.
- **ZIP 안 `PACKAGE_VERSION.txt`:** `source_commit=5ce9d8e`, `edition=learner|creator`.
- **설치 파일의 모델 확인 방식:** 모델 주소와 SHA-256을 설치 파일 안에 넣었습니다(Inno Setup `Hash:`). Release의 `SHA256SUMS.txt`를 바꿔도 설치에는 영향이 없습니다.

## 3. 타임라인 요약

| 날짜 | 한 일 | 주요 커밋 |
|---|---|---|
| 12-10 | 기존 크롬 애드온 세션에서 로컬 LLM 실측 교훈 정리 → 아이데이션(대시보드 에이전트) → 폴더·계획 문서 | `71f49b6` |
| 12-11 | D-007~D-009(데이터 공장 분리, 여러 앱, LLM 포함 반입) → 데이터 공장·LLM 연결·속도 실측 → 공통 엔진 → 하위 에이전트 4개 병렬로 앱 3개와 데이터 공장 LLM 구현 → 통합 | `9c201cf`, `0307947`, `f7862de`, `4142337` |
| 12-11 | 메뉴·반입 패키지 생성기·채점표·따라하기 → 개요 페이지 → 단독 측정 18칸(사용자 요청으로 한 번 쉼) | `6b9fe4b`~`a65063a` |
| 12-11 | D-011: VOC 분류 + 하이브리드 라우터, 발표 슬라이드(하위 에이전트 2개 병렬) | `26806ab`, `2ac0930` |
| 12-11 | 진행 대본, 패키지 0.1.0 → D-012 공개 저장소·두 판(learner/creator) → Release 업로드 → Inno Setup 설치 파일 | `4dd6f0e`~`8445e72` |
| 12-13 | 화면 공유용 진행 화면(16장)·붙여 넣을 지시문·진행 자료 ZIP | `b4745c8`~`d535386` |
| 12-15 | 순서도, 16장 기준 진행 대본을 진행 자료에 추가 | `ec5bdb7`, `1790f49` |

전체 커밋 목록은 부록 A에 있습니다.

## 4. 구조

```
llm_lab/
  datagen/   데이터 공장: 설계도(JSON) → 행 생성(같은 seed면 같은 파일) → 숨긴 사건 실측 → input/·answer/ 분리
             llm_writer(LLM이 설계도 작성), row_demo(LLM이 행 직접 쓰기 시연), hidden 열·글 조합(VOC용)
  core/      llm(llama-server 켜고 끄기·JSON 스키마 강제 호출), agent(ask_json 판단→검사→되묻기, RunLog),
             table(CSV·열 요약·날짜 읽기), aggregate(안전한 집계 요청), charts(SVG)
  apps/      dashboard · analyst · forecast · voc  (각각 __main__ + score.py)
  menu.py    start.bat이 부르는 번호 메뉴(0~11)
tools/       bench_speed · scoreboard · build_overview · build_slides · build_package(두 판) ·
             build_installer(Inno Setup) · build_session_kit · verify_package
blueprints/  easy_sales · cs_tickets · hard_orders · voc_tickets (+ drafts: LLM이 쓴 설계도)
guide/       README(따라하기 0~8) · PLAYBOOK(이전판 대본) · SESSION_DECK(진행 화면 16장) · TALK_SCRIPT(16장 대본) ·
             SESSION_FLOW(순서도) · SESSION_PROMPTS(지시문 0~6, md/txt) · RESULTS_DECK(결과 슬라이드 고정 사본)
tests/       unittest 128개 (datagen 10·LLM 20·VOC 8, core 4, dashboard 19, analyst 24, forecast 28, voc 15)
```

- **코드 규모:** `llm_lab/`·`tools/` Python 약 13,600줄.
- **실행 엔진:** llama.cpp b13145 Windows CPU판.
- **내장 Python:** embeddable 3.12.10.
- **모델:** Qwen3.5 2B·4B Q4_K_M(Apache-2.0).

## 5. 결정 색인 (정본: `docs/DECISIONS.md`)

| 결정 | 요지 |
|---|---|
| D-001 | 대시보드 에이전트(→ D-008에서 앱 중 하나로) |
| D-002·D-007 | 원천 데이터는 LLM이 설계도만 쓰고 코드가 행 생성, 데이터 공장 단독 실행 |
| D-003 | 숨긴 사건을 정답지로 채점, 앱에는 input만 |
| D-004 | LLM은 판단만, JSON 스키마 강제, 코드 검증 후 되묻기 |
| D-005 | 결론은 측정표 |
| D-006 | Python 표준 라이브러리만 |
| D-008 | 공통 엔진 위 앱 여러 개(대시보드·분석·예측) |
| D-009 | 반입 패키지에 엔진·Python·모델 포함, GitHub Release, 2GiB 넘는 모델은 분할 |
| D-010 | 작은 모델용 규칙(enum, 한 줄 JSON, 재시도 seed 변경), 측정은 단독 실행 |
| D-011 | VOC 분류 + 하이브리드 라우터(2B → 4B → 클라우드 모의), HTML 슬라이드 |
| D-012 | 공개 저장소, 실습자용·제작자용 두 판 |

## 6. 검증 상태 (실제로 확인한 것만)

| 항목 | 상태 | 근거 |
|---|---|---|
| 단위 시험 | 128개 통과 | 2026-12-17 직접 실행 |
| 기존 데이터 설계도 재현성 | 같은 seed로 바이트 동일 | 시험 + VOC 확장 전후 manifest 해시 비교 |
| 단독 측정 18칸 | 완료 | `docs/measurements/05_scoreboard.md`(이 PC CPU, 각 1회) |
| VOC·라우터 200건 | 완료 | `docs/measurements/06_voc_router.md`(측정 중 다른 프로그램이 CPU 약 17% 사용) |
| 반입 ZIP | 새 폴더에 풀어 점검·데이터 생성·예측·VOC 실행·채점표·개요·슬라이드 생성까지 | 2026-12-11 |
| 설치 파일 | learner로 2B만 선택해 조용히 설치 → 2B 실제 다운로드·체크섬 → VOC 실행 → 제거 시 폴더·바로가기 삭제 | 2026-12-11. creator 설치 파일은 같은 생성기 산출물이라 따로 설치하지 않음 |
| 진행 화면 | 장별 글 넘침·겹침을 페이지 안에서 계산, 일부 장을 그림으로 확인 | 2026-12-13~15 |
| 회사 노트북 실측 | **안 함** | 사용자가 회사 노트북 두 대(진행자용·실습자용) 설치를 마쳤다고 알려 옴(대화). 속도·결과 숫자는 없음 |
| 실제 클라우드 비교 | **안 함** | 비용은 claude-api 스킬 단가표(캐시 2026-11-03) 기준 추정 |

## 7. 알려진 문제와 위험 (검토 중점)

| # | 내용 | 영향 | 상태 |
|---|---|---|---|
| 1 | 메뉴에서 모델을 고를 때 **Enter의 기본값이 4B**입니다. 4B를 안 받은 PC에서 Enter를 누르면 "모델을 하나로 고를 수 없습니다" 오류가 납니다 | 실습 중 막힘 | 진행 화면·대본에 안내만 함. 코드 미수정(`llm_lab/menu.py::_pick_model`) |
| 2 | 메뉴 10번 "단계 넘기기"는 4B가 필요합니다 | 2B만 받은 PC에서 실패 | 안내만 함(2번 "전부 2B" 사용) |
| 3 | Release 태그(`ff4ac34`)와 파일의 기준 커밋이 다르고, 같은 태그에 파일을 추가·교체했습니다 | 재현성·추적성 | 위 2.3 표로 기록 |
| 4 | 설치 파일에 코드 서명이 없습니다 | SmartScreen 경고, 회사 보안 차단 가능 | 안내 문구만 |
| 5 | 저장소 코드 자체의 라이선스가 정해지지 않았습니다(포함된 오픈소스 라이선스만 `licenses/`) | 공개 저장소지만 재사용 권리 없음 | 사용자 결정 대기 |
| 6 | 측정은 모두 이 PC(Ryzen 7 5800X) CPU, 각 칸 1회입니다. 분석 4B·보통 데이터는 개발 중 2/3, 단독 1/3처럼 흔들림 | 결론의 강도 | 문서에 명시 |
| 7 | 문서에 "회사 상급자·AI 비용 절감" 배경과 노트북 기종명이 있습니다. 회사명·개인정보는 없음(공개 전 검사) | 공개 저장소 노출 | 사용자 인지 |
| 8 | `guide/PLAYBOOK.md`는 이전 진행안(결과 슬라이드 기준, 2시간 30분) 기준입니다. 최신 대본은 `guide/TALK_SCRIPT.html` | 혼동 | 진행 자료 목차에 "이전판" 표시 |
| 9 | 메뉴 8번 채점표는 `llm_lab` 앱의 실행만 채점합니다. 상급자가 직접 만든 코드(`my_lab/`)는 지시문 4의 채점 스크립트로 따로 채점 | 오해 소지 | 따라하기 8단계 안내 수정함 |
| 10 | 결과 슬라이드(`slides/deck.*`)는 다시 만들 때 최신 실행으로 바뀝니다. 진행 자료에는 고정 사본(`guide/RESULTS_DECK.*`)을 씀 | 숫자가 바뀔 수 있음 | 고정 사본으로 대응 |
| 11 | 루트 워크스페이스 저장소의 세 파일 변경이 미커밋입니다 | 루트 문서와 실제 폴더의 불일치 가능 | 2.2 참고 |
| 12 | VOC 클라우드 경로(`llm_lab/apps/voc/cloud.py`)는 한 번도 실행하지 않았습니다(`--allow-cloud` + 환경변수 키가 필요) | 실제 호출 시 형식 오류 가능 | 켜기 전 사용자 승인·시험 호출 필요 |

## 8. 검토해 주면 좋은 것

1. **정확성:** 채점 규칙(`llm_lab/apps/*/score.py`)이 결론(측정표)과 맞는지. 특히 VOC "넘김 적중"의 부풀림 처리, 예측 MAPE 계산
2. **정답 격리:** 앱 코드가 `answer/`를 읽지 않는지(D-003)
3. **설치·반입:** `tools/build_package.py`, `tools/build_installer.py`, `tools/verify_package.py`의 경로 처리, 판별 제외(learner의 PLAYBOOK 제외), 생성 페이지 제외
4. **안전:** llama-server를 127.0.0.1에만 여는지, 서버를 반드시 끄는지, ZIP 풀기 경로 처리
5. **진행 자료의 사실 일치:** `guide/SESSION_DECK.html`·`TALK_SCRIPT.html`의 "이렇게 나오면 성공" 문구와 메뉴 번호가 실제 프로그램 출력과 맞는지
6. **문서와 숫자:** README·측정 문서의 숫자가 `runs/` 원본과 맞는지(이 PC에서만 가능)

## 9. 다른 AI에게 보낼 검토 요청 문구 (붙여 넣기용)

```
C:\AI_Workspace\10_Local_LLM_Agent 저장소(원격: https://github.com/Link-1214/local-llm-agent-lab, 브랜치 main)를 검토하고 확인해 주세요.
먼저 docs/tasks/2026-12-17_handoff_review.md 를 읽고, 그 문서 0장의 읽는 순서와 경계를 지켜 주세요.
- 코드와 정본 문서는 고치지 말고, 결과는 docs/reviews/2026-12-xx_external_<주제>.md 로만 남겨 주세요.
- 원격 push, GitHub Release 수정, 모델·패키지 다운로드, 실제 클라우드 API 호출은 하지 마세요.
- data/*/answer/ 는 채점 코드 확인 목적 외에는 열지 마세요.
검토 중점은 인계 문서 7장(알려진 문제)과 8장(검토해 주면 좋은 것)입니다.
발견 사항마다 근거(파일:줄), 발생 조건, 영향, 권장 조치, 심각도(높음/중간/낮음)를 적고,
실제로 실행해 확인한 것과 코드만 읽고 추정한 것을 구분해 주세요.
시험은 python -m unittest discover -s tests -t . 로 돌릴 수 있습니다(현재 128개 통과).
```

## 부록 A. 전체 커밋 목록 (`main`, 오래된 순)

```
12-10 23:59 71f49b6 docs: add workspace rules and kickoff plan
12-11 00:03 9c201cf docs: split data factory, add app menu and LLM-bundled package plan (D-007..D-009)
12-11 00:35 0307947 feat: add data factory, local LLM client and CPU speed benchmark
12-11 00:40 f7862de feat: add shared core for apps (tables, safe aggregation, agent loop, SVG charts)
12-11 00:45 6b9fe4b feat: add start menu, release package builder and package checker
12-11 00:46 73ffa96 docs: add follow-along guide draft and scoreboard tool
12-11 03:53 4142337 feat: add LLM blueprint writer, dashboard, analyst and forecast apps
12-11 03:54 73e6b93 docs: fill guide steps 4-6 and record D-010 small-model rules
12-11 03:59 f1e169f feat: add overview page generator (concepts, structure, measurements)
12-11 04:10 cda3b0f docs: record pause state and resume steps
12-11 09:40 a65063a docs: add solo scoreboard (18 cells) and finalize overview conclusions
12-11 12:08 26806ab docs: record D-011 (hybrid router, VOC batch, HTML slides)
12-11 13:14 2ac0930 feat: add VOC batch with hybrid router, slide deck generator
12-11 13:31 4dd6f0e docs: add facilitator playbook, VOC guide step, menu items 10-11
12-11 13:34 fb22621 docs: record package 0.1.0 build and fresh-folder test
12-11 13:34 1c51b50 docs: mention VOC app and playbook in release notes
12-11 14:37 5ce9d8e feat: build creator and learner package editions; add repository README
12-11 14:38 ff4ac34 docs: record public repository and two package editions (D-012)
12-11 15:51 b73065d feat: build per-edition Inno Setup installers that download models with checksums
12-11 15:55 8445e72 docs: point README and release notes to the installers
12-13 21:50 b4745c8 docs: add screen-share session deck and copyable prompts for the hands-on session
12-13 22:15 28e832a docs: hide facilitator notes on the shared screen; add slide mode and notes PDF
12-13 22:23 893035c docs: explain tokens plainly on the concept slide
12-13 23:01 470e51a docs: move facilitator steps off slide 13, drop decision slide, add prompts txt
12-13 23:03 d535386 feat: bundle session materials into a downloadable session kit
12-15 23:13 ec5bdb7 docs: add session flowchart and include it in the session kit
12-15 23:24 1790f49 docs: add 16-slide talk script and include it in the session kit
```

(시각은 커밋 시각, 로컬 시간대. 실제 값은 `git log --reverse --date=format:'%m-%d %H:%M' --format='%ad %h %s'`로 확인.)
