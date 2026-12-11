# 데이터 공장 (datagen) 사용법과 설계도 형식

설계도(JSON) 하나에서 원천 CSV와 채점용 정답지를 만듭니다. 행은 코드가 만들고 LLM은 쓰지 않습니다. 같은 설계도와 같은 `seed`면 언제나 같은 파일이 나옵니다(D-007).

## 쓰는 법 (`10_Local_LLM_Agent` 폴더에서)

```
python -m llm_lab.datagen list                                   # 기본 설계도 목록
python -m llm_lab.datagen check blueprints/cs_tickets.json       # 설계도만 검사
python -m llm_lab.datagen make  blueprints/cs_tickets.json       # data/cs_tickets/ 에 생성
python -m llm_lab.datagen make  blueprints/cs_tickets.json --seed 7 --out data/cs_tickets_s7
```

- 끝나면 숨긴 사건마다 "기대 배율 / 실측 배율 / 보임·안 보임"을 출력합니다. 하나라도 안 보이면 종료 코드 1입니다.
- 설계도가 틀리면 고칠 곳을 모두 번호 목록으로 보여 주고 종료 코드 2입니다. 이 목록은 나중에 LLM이 쓴 설계도를 고치게 할 때 그대로 돌려줍니다.

## 기본 설계도

| 파일 | 난이도 | 표 | 함정 | 숨긴 사건 |
|---|---|---|---|---|
| `easy_sales.json` | 쉬움 | 1개 | 거의 없음(영어 열, ISO 날짜) | 잠실점 이틀 주문 3배, 디저트 2주 객단가 1.4배 |
| `cs_tickets.json` | 보통 | 2개 | 한글 열, `2026.07.06 07:11` 형식 날짜, 숫자 상담원ID, 만족도 빈 값 55% | 결제 문의 하루 4배, 상담원 1007 처리시간 1.7배, 채팅 기록 하루 누락 |
| `hard_orders.json` | 어려움 | 3개(연결 필요) | 8자리 숫자 날짜, 숫자 주문번호·지점코드, 원 단위 정가와 천 원 단위 할인액 | P1023 일주일 5배, 17번 지점 3일 기록 없음, 5일간 배송소요일 1.8배 |
| `voc_tickets.json` | VOC 분류용 | 1개 | 문의 글 1,136건. 정답 라벨(문의유형 6·감정 3·긴급도 3)은 숨긴 열이라 input/에 없음. 약 15%는 일부러 애매한 글 | 없음(사건 대신 숨긴 라벨을 채점) |

## 결과 폴더

```
data/<이름>/
  input/<표>.csv          앱에 주는 것. UTF-8 BOM(엑셀에서 한글이 안 깨짐)
  answer/answer_key.json  열 역할 정답, 숨긴 사건(기대·실측 배율), 예측 구간 일별 건수
  answer/blueprint.json   정규화된 설계도
  answer/holdout_<표>.csv 예측 검증 구간의 실제 행
  answer/hidden_<표>.csv  숨긴 열(`hidden: true`)과 행을 잇는 id 열. 숨긴 열이 있을 때만
  manifest.json           파일별 SHA-256, 행 수
```

앱에는 `input/`만 줍니다. `answer/`를 앱이나 앱의 LLM에게 보여 주면 채점이 무의미해집니다.

## 설계도 형식

```jsonc
{
  "name": "cs_tickets",            // 영어 소문자·숫자·밑줄
  "title": "[보통] ...",
  "seed": 202,
  "start_date": "2026-07-06",
  "days": 126,                     // 14~730
  "tables": [ /* 표 */ ],
  "events": [ /* 숨긴 사건 */ ],
  "forecast": {"table": "tickets", "holdout_days": 14}   // 또는 null
}
```

**표**
- `kind: "dimension"`: `rows`(고정 행 수)와 `columns`
- `kind: "fact"`: 날짜마다 행이 생깁니다.
  - `daily`: `base`(하루 기본 행 수), `weekday_factors`(월~일 7개), `trend_percent_per_week`, `noise_percent`
  - `date_column`: `name`, `format`(strftime, 예 `%Y.%m.%d %H:%M`), `hour_weights`(0~23시 24개, 생략 가능)

**열 (`columns`)** — 공통으로 `null_percent`(빈 값 비율, id 제외)
| kind | 필수 | 선택 |
|---|---|---|
| `id` | — | `prefix`(빈 문자열이면 숫자 id), `start` |
| `category` | `values`: `{값: 비중}` | |
| `number` | `mean` | `sd`, `min`, `max`, `decimals`(0~4), `distribution`(`normal`/`lognormal`), `factor_by`: `{column, factors: {값: 배율}}` |
| `ref` | `table`(dimension 표), `column` | |
| `text` | `samples` 또는 `samples_by`: `{column, samples: {값: [글]}}` | |

`factor_by`와 `samples_by`의 기준 열은 이 열보다 앞에 있어야 합니다.

**숨긴 열 (`hidden: true`, VOC용)** — id가 아닌 어떤 열에도 붙일 수 있습니다.
- 그 열은 `input/<표>.csv`에 쓰지 않고 `answer/hidden_<표>.csv`(id 열 + 숨긴 열)에만 씁니다. 앱이 맞혀야 할 정답 라벨용입니다.
- 숨긴 열이 있는 표에는 id 열이 꼭 있어야 합니다(정답과 입력 행을 잇는 열). id 열 자체는 숨길 수 없습니다.
- 숨긴 열도 다른 열의 `factor_by`·`samples_by`·`compose` 기준으로 쓸 수 있습니다. 정답지의 열 목록에는 `"hidden": true`가, 표에는 `hidden_file`이 붙습니다.

**글 조립 (`text` 열의 `compose`, VOC용)** — `samples`·`samples_by` 대신 씁니다.
```jsonc
{"name": "본문", "kind": "text", "compose": {
  "separator": " ",            // 조각 사이 글자(기본 공백)
  "shuffle_middle": true,      // 처음·마지막 조각은 두고 가운데 조각 순서를 섞음(기본 false)
  "parts": [
    {"pick": ["", "안녕하세요."]},                                  // 고정 목록에서 하나
    {"by": ["문의유형", "애매여부"], "pick": {"환불|애매": ["..."]}}, // 앞 열 값(여러 개면 |로 이음)에 따라 고름
    {"by": "감정", "pick": {"부정": ["..."], "중립": [""]}},
    {"percent": 40, "pick": ["사진 첨부합니다."]}                    // 40% 확률로만 넣음
  ]}}
```
- 빈 글 `""`을 고르면 그 조각은 빠집니다(예: 중립 감정은 대개 감정 문장 없음).
- `by` 열은 이 열보다 앞에 있어야 하고, 그 열들이 category면 **모든 값 조합**의 글 목록이 있어야 합니다(빠진 조합을 검사가 알려 줌).
- 기존 설계도는 이 선택 사항을 쓰지 않으므로 같은 seed면 전과 같은 바이트로 나옵니다(2026-12-11 easy_sales·cs_tickets·hard_orders의 모든 파일 SHA-256 비교로 확인).

**VOC 설계도(`voc_tickets.json`)의 짜임:** 첫인사 → [유형·애매여부별 핵심 문장, 감정 문장, 긴급도 단서, 40% 잡음] 순서 섞기 → 끝인사.
- 애매한 글은 정답이 논쟁적입니다. 예: "배송이 2주째 안 와서 취소하려고요. 돈은 바로 돌려주시나요?"의 정답은 환불이지만 배송으로 봐도 이상하지 않습니다.
- 잡음 중 일부("지난번 교환 건은 잘 해결됐어요", "결제는 카드로 했어요")는 다른 유형 단어를 넣어 단어 규칙을 헷갈리게 합니다.

**숨긴 사건 (`events`)** — 기간은 시작 7일 뒤부터, 예측 검증 구간 전까지
| kind | 뜻 | 필수 |
|---|---|---|
| `volume` | 조건에 맞는 행 수를 배율만큼 늘리거나 줄임 | `factor`(0.8 미만 또는 1.2 초과) |
| `metric` | 조건에 맞는 행의 수치 열을 배율만큼 바꿈 | `column`(number 열), `factor` |
| `drop` | 조건에 맞는 행을 지움(기록 누락) | `percent`(30~100) |

공통: `id`, `title`(사람이 읽는 설명), `table`(fact 표), `start`, `days`, `filter`(`{category·ref 열: 값}`, 비우면 전체)
