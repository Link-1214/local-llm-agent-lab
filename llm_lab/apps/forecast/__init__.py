"""
Local LLM Lab - Forecast App (예측 FCST)

역할:
- 입력 데이터에서 하루 행 수(선택: 수치 열 합계)를 예측하는 에이전트(D-008).
- LLM은 판단만 한다: 표·날짜 열 고르기, 시계열 성격과 후보 방법·설정 고르기, 설명 3줄.
- 코드가 한다: 시계열·요약, 방법 계산(methods.py), 최근 14일 검증과 선택(backtest.py), 파일 쓰기(report.py).
- 비교 시연: LLM이 최근 8주 값을 보고 숫자를 직접 쓰게 해, 같은 방식으로 오차를 잰다.

모듈:
- methods.py: 고정 메뉴 방법(표준 라이브러리), 설정 검증
- series.py: 일별 시계열, 숫자 요약, 이상한 날, MAPE·MAE
- backtest.py: 단일 분할 검증과 최선 방법 선택
- steps.py: LLM 단계별 스키마·지시문·검증·대체값
- pipeline.py: 실행 순서
- report.py: forecast.csv, forecast.html
- score.py: 숨겨 둔 실제값과 채점(앱과 분리, answer/를 읽는 유일한 모듈)

쓰는 법:
    python -m llm_lab.apps.forecast --data data/cs_tickets --model 4B
    python -m llm_lab.apps.forecast.score runs/<실행 폴더> data/cs_tickets
"""
