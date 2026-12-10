"""
Local LLM Lab - Analysis Report Agent (D-008)

역할:
- 질문에서 시작해 LLM이 집계를 하나씩 고르고(query) 코드가 실행·요약하는 도구 반복 에이전트다.
- 끝나면 LLM이 발견(findings) JSON과 짧은 보고서를 쓰고, 코드가 발견마다 숫자를 다시 계산해 확인한다.

구성:
- `actions.py`: 한 단계의 행동 JSON 스키마, 검사(열·값·반복), 집계 요약 문장
- `hints.py`: 집계 결과에서 "평소와 다른 구간"을 코드가 계산(작은 모델을 붙잡아 주는 주된 장치)
- `findings.py`: 발견 JSON 스키마·검사·코드 확인
- `runner.py`: 반복 실행, 프롬프트, 실행 기록
- `report.py`: report.md / report.html / 차트 SVG
- `score.py`: 정답지 채점(앱 실행과 분리. answer/는 여기서만 읽는다)
"""
