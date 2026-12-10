"""실습 패키지 공통 예외. 사용자용 한국어 메시지와 개발자용 상세를 분리한다."""

from __future__ import annotations


class LabError(Exception):
    """Base error whose user_message can be shown to people and fed back to an LLM."""

    default_message = "작업을 완료할 수 없습니다."

    def __init__(self, user_message: str | None = None, *, detail: str | None = None) -> None:
        self.user_message = user_message or self.default_message
        self.detail = detail
        super().__init__(detail or self.user_message)


class BlueprintError(LabError):
    """Raised when a data blueprint is malformed or inconsistent."""

    default_message = "데이터 설계도를 확인해 주세요."


class LLMError(LabError):
    """Raised when the local LLM server cannot start or returns an unusable reply."""

    default_message = "로컬 LLM 응답을 받을 수 없습니다."


class GenerationError(LabError):
    """Raised when rows cannot be generated from a valid blueprint."""

    default_message = "데이터를 만들 수 없습니다."
