"""
Local LLM Lab - VOC Classification Batch + Hybrid Router (D-011)

역할:
- 고객 문의 글 수백 건에 문의유형·감정·긴급도를 붙이는 대량 분류 배치.
- 작은 로컬 모델(2B)이 먼저 처리하고, 신호(형식 실패·두 답 불일치·낮은 확신·코드 규칙)에 걸린 건만
  4B → 클라우드(Claude, 기본 모의)로 넘긴다. "몇 %를 로컬에서 끝냈고 그때 정확도는 얼마인가"를 숫자로 남긴다.

모듈:
- labels.py: 라벨 목록, 배치 스키마, 답 검사, 코드 규칙 신호
- classify.py: 배치 분류(고정 지시문 + 번호 붙인 문의 목록)
- router.py: 신호 계산과 넘김 규칙
- cloud.py: 클라우드 가격표·토큰 추정·(선택) 실제 Claude 호출
- pipeline.py: 경로별 실행 순서
- report.py: classified.csv, escalated.csv, report.html, result.json
- score.py: 정답(answer/hidden_<표>.csv)과 채점(앱과 분리, answer/를 읽는 유일한 모듈)

쓰는 법:
    python -m llm_lab.apps.voc --data data/voc_tickets --route local-2B --limit 200 --samples 2
    python -m llm_lab.apps.voc --data data/voc_tickets --route cascade --signal disagree_type --limit 200
    python -m llm_lab.apps.voc.score runs/<실행 폴더> data/voc_tickets
"""
