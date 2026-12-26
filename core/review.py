"""Exam-review data models, sample material and optional LLM workflows."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .ingest import truncate_text
from .llm import call_json
from .sample_data import (
    SAMPLE_EXAM,
    SAMPLE_FRAMEWORK,
    SAMPLE_PRACTICE,
    SAMPLE_WRONG_NUMBERS,
)


class ReviewInputError(ValueError):
    """Invalid review-related user input."""


class KnowledgePointOut(BaseModel):
    name: str
    description: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def clean_name(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        if not text:
            raise ValueError("知识点名称不能为空")
        return text

    @field_validator("description", mode="before")
    @classmethod
    def clean_description(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class SectionOut(BaseModel):
    title: str
    knowledge_points: list[KnowledgePointOut] = Field(min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def clean_title(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class ChapterOut(BaseModel):
    title: str
    summary: str = ""
    sections: list[SectionOut] = Field(min_length=1)

    @field_validator("title", "summary", mode="before")
    @classmethod
    def clean_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class FrameworkOut(BaseModel):
    title: str = "未命名教材"
    chapters: list[ChapterOut] = Field(min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def clean_title(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        return text or "未命名教材"


class ExamQuestionOut(BaseModel):
    number: int
    stem: str
    options: list[str] = Field(default_factory=list)
    answer: str = "未知"
    explanation: str = ""
    knowledge_point: str = "未分类"

    @field_validator("number", mode="before")
    @classmethod
    def parse_number(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("题号必须是整数")
        if isinstance(value, int):
            return value
        match = re.search(r"\d+", str(value))
        if not match:
            raise ValueError("题号必须是整数")
        return int(match.group())

    @field_validator("stem", mode="before")
    @classmethod
    def clean_stem(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        if not text:
            raise ValueError("题干不能为空")
        return text

    @field_validator("options", mode="before")
    @classmethod
    def clean_options(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return []

    @field_validator("answer", mode="before")
    @classmethod
    def clean_answer(cls, value: Any) -> str:
        if value is None:
            return "未知"
        if isinstance(value, list):
            value = "；".join(str(item) for item in value)
        text = str(value).strip()
        return text or "未知"

    @field_validator("explanation", mode="before")
    @classmethod
    def clean_explanation(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("knowledge_point", mode="before")
    @classmethod
    def clean_knowledge_point(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        return text or "未分类"


class ExamOut(BaseModel):
    title: str = "导入的试卷"
    questions: list[ExamQuestionOut] = Field(min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def clean_title(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        return text or "导入的试卷"

    @model_validator(mode="after")
    def unique_numbers(self) -> "ExamOut":
        numbers = [question.number for question in self.questions]
        if len(numbers) != len(set(numbers)):
            raise ValueError("题目编号必须唯一")
        return self


class PracticeQuestionOut(BaseModel):
    stem: str
    options: list[str]
    answer_index: int
    explanation: str = ""

    @field_validator("stem", mode="before")
    @classmethod
    def clean_stem(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        if not text:
            raise ValueError("题干不能为空")
        return text

    @field_validator("options", mode="before")
    @classmethod
    def clean_options(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("options 必须是选项列表")
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if len(cleaned) < 2:
            raise ValueError("选择题至少需要两个选项")
        return cleaned

    @field_validator("answer_index", mode="before")
    @classmethod
    def parse_answer_index(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("answer_index 必须是整数")
        if isinstance(value, int):
            return value
        text = str(value).strip()
        if re.fullmatch(r"[A-Za-z]", text):
            return ord(text.upper()) - ord("A")
        match = re.search(r"\d+", text)
        if match:
            return int(match.group())
        raise ValueError("answer_index 必须是整数")

    @field_validator("explanation", mode="before")
    @classmethod
    def clean_explanation(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @model_validator(mode="after")
    def valid_answer_index(self) -> "PracticeQuestionOut":
        if not 0 <= self.answer_index < len(self.options):
            raise ValueError("answer_index 超出选项范围")
        return self


class PracticeSetOut(BaseModel):
    knowledge_point: str = ""
    questions: list[PracticeQuestionOut] = Field(min_length=1)


SNAPSHOT_VERSION = 1


def normalize_framework(data: FrameworkOut | dict[str, Any]) -> dict[str, Any]:
    """Convert a framework to the plain dict shape used by the UI."""

    raw = data.model_dump() if isinstance(data, FrameworkOut) else data
    chapters: list[dict[str, Any]] = []
    counter = 0
    for chapter in raw.get("chapters", []):
        sections: list[dict[str, Any]] = []
        for section in chapter.get("sections", []):
            points: list[dict[str, Any]] = []
            for point in section.get("knowledge_points", []):
                counter += 1
                points.append(
                    {
                        "id": f"kp{counter}",
                        "name": str(point.get("name", "")).strip(),
                        "description": str(point.get("description", "")).strip(),
                    }
                )
            sections.append({"title": str(section.get("title", "")).strip(), "knowledge_points": points})
        chapters.append(
            {
                "title": str(chapter.get("title", "")).strip(),
                "summary": str(chapter.get("summary", "")).strip(),
                "sections": sections,
            }
        )
    return {"title": str(raw.get("title", "")).strip() or "未命名教材", "chapters": chapters}


def flatten_knowledge_points(framework: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not framework:
        return []
    flat: list[dict[str, Any]] = []
    for chapter in framework.get("chapters", []):
        for section in chapter.get("sections", []):
            for point in section.get("knowledge_points", []):
                flat.append(
                    {
                        "id": point.get("id", ""),
                        "name": point.get("name", ""),
                        "description": point.get("description", ""),
                        "chapter": chapter.get("title", ""),
                        "section": section.get("title", ""),
                    }
                )
    return flat


def sample_framework() -> dict[str, Any]:
    return normalize_framework(SAMPLE_FRAMEWORK)


def sample_exam() -> dict[str, Any]:
    return ExamOut.model_validate(SAMPLE_EXAM).model_dump()


def sample_wrong_numbers() -> set[int]:
    return parse_wrong_numbers(SAMPLE_WRONG_NUMBERS)


def parse_wrong_numbers(text: str, valid_numbers: set[int] | None = None) -> set[int]:
    """Parse strings such as ``2, 5, 6-8`` into a set of question numbers."""

    cleaned = text.strip()
    if not cleaned:
        return set()
    cleaned = cleaned.replace("第", " ").replace("题", " ")
    cleaned = re.sub(r"[，、;；]", ",", cleaned)
    tokens = [token for token in re.split(r"[\s,]+", cleaned) if token]
    numbers: set[int] = set()
    for token in tokens:
        match = re.fullmatch(r"(\d+)\s*[-~–—]\s*(\d+)", token)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if start > end:
                start, end = end, start
            numbers.update(range(start, end + 1))
        elif token.isdigit():
            numbers.add(int(token))
        else:
            raise ReviewInputError(f"无法识别错题题号“{token}”。请写成 2, 5, 6-8 这样的格式。")
    if valid_numbers is not None:
        invalid = numbers - set(valid_numbers)
        if invalid:
            raise ReviewInputError(
                "这些题号不在本次试卷中：" + "、".join(str(number) for number in sorted(invalid))
            )
    return numbers


def make_wrong_book(exam: dict[str, Any], wrong_numbers: set[int]) -> list[dict[str, Any]]:
    return [
        dict(question)
        for question in exam.get("questions", [])
        if int(question.get("number", 0)) in wrong_numbers
    ]


def analyze_weak_points(
    exam: dict[str, Any], wrong_numbers: set[int]
) -> list[dict[str, Any]]:
    """Aggregate accuracy by knowledge point.

    Questions not listed in ``wrong_numbers`` are treated as answered correctly.
    """

    stats: dict[str, dict[str, int]] = {}
    for question in exam.get("questions", []):
        kp = str(question.get("knowledge_point") or "未分类")
        entry = stats.setdefault(kp, {"total": 0, "wrong": 0})
        entry["total"] += 1
        if int(question.get("number", 0)) in wrong_numbers:
            entry["wrong"] += 1

    result = []
    for name, counts in stats.items():
        total = counts["total"]
        wrong = counts["wrong"]
        result.append(
            {
                "knowledge_point": name,
                "total": total,
                "wrong": wrong,
                "accuracy": (total - wrong) / total if total else 0.0,
            }
        )
    result.sort(key=lambda item: (item["accuracy"], -item["wrong"], item["knowledge_point"]))
    return result


def sample_practice(kp_name: str) -> dict[str, Any] | None:
    raw = SAMPLE_PRACTICE.get(kp_name)
    if not raw:
        return None
    validated = PracticeSetOut.model_validate(
        {"knowledge_point": kp_name, "questions": raw}
    )
    return {
        "knowledge_point": kp_name,
        "questions": [question.model_dump() for question in validated.questions],
        "source": "sample",
    }


def generate_framework_with_ai(text: str, title: str = "") -> dict[str, Any]:
    trimmed, _ = truncate_text(text)
    if len(trimmed) < 20:
        raise ReviewInputError("教材文本太短，至少需要 20 个字符。")
    system = (
        "你是一名学科教研员，需要把教材文本整理成知识框架。"
        "只输出 JSON 对象，不要输出 Markdown。JSON 结构必须是："
        '{"title":"书名或章节名","chapters":[{"title":"章标题","summary":"本章一句话概括",'
        '"sections":[{"title":"节标题","knowledge_points":[{"name":"知识点名称",'
        '"description":"一句话说明"}]}]}]}。'
        "要求：1. 忠实于原文，不添加原文不支持的内容；2. 知识点名称简洁，description 用一句话说明；"
        "3. 分成 1 到 5 章，每章 1 到 4 节，每节 1 到 6 个知识点；4. 使用中文。"
    )
    user = f"教材/章节名称：{title.strip() or '未命名'}\n\n教材文本：\n{trimmed}"
    parsed = call_json(system, user, FrameworkOut, max_tokens=4000, temperature=0.2)
    normalized = normalize_framework(parsed)
    if not flatten_knowledge_points(normalized):
        raise ReviewInputError("AI 没有提取到知识点，请尝试换一段更完整的教材文本。")
    return normalized


def parse_exam_with_ai(
    text: str, framework: dict[str, Any] | None = None
) -> dict[str, Any]:
    trimmed, _ = truncate_text(text)
    if len(trimmed) < 20:
        raise ReviewInputError("试卷文本太短，至少需要 20 个字符。")

    knowledge_points = flatten_knowledge_points(framework)
    kp_lines = "\n".join(
        f"- {point['name']}：{point['description']}" for point in knowledge_points[:30]
    )
    system = (
        "你是一名阅卷与题目整理助手。请从文本中提取题目，只输出 JSON 对象，不要输出 Markdown。"
        '结构：{"title":"试卷标题","questions":[{"number":1,"stem":"题干","options":["选项1"],'
        '"answer":"标准答案","explanation":"解析","knowledge_point":"知识点"}]}。'
        "要求：1. 题号保留原文编号，必须为整数；没有编号时按顺序从 1 开始。"
        "2. options 只用于选择题；没有选项就用空数组。"
        "3. answer 必须来自文本中明确给出的参考答案；如果文本没有给出答案，填“未知”，不要自行编造答案。"
        "4. explanation 优先使用文本中的解析；没有解析时，可基于已知答案写简短解题思路；"
        "如果答案未知，解释中要说明无法确认答案。"
        "5. knowledge_point 优先从下方知识点列表中选择；没有合适的或没有提供列表时，"
        "根据题目内容给出简短的知识点名称。6. 只输出 JSON。"
    )
    user_parts = []
    if kp_lines:
        user_parts.append(f"可选知识点：\n{kp_lines}")
    user_parts.append(f"试卷/作业文本：\n{trimmed}")
    parsed = call_json(system, "\n\n".join(user_parts), ExamOut, max_tokens=5000, temperature=0.2)
    result = parsed.model_dump()
    if not result.get("questions"):
        raise ReviewInputError("AI 没有识别出题目，请检查文本内容。")
    return result


def generate_practice_with_ai(
    kp_name: str, description: str = "", count: int = 3
) -> dict[str, Any]:
    if not kp_name.strip():
        raise ReviewInputError("请选择一个知识点。")
    system = (
        "你是一名出题老师。请围绕指定知识点生成单项选择题，只输出 JSON 对象，不要输出 Markdown。"
        '结构：{"knowledge_point":"知识点","questions":[{"stem":"题干","options":["选项1",'
        '"选项2","选项3","选项4"],"answer_index":0,"explanation":"解析"}]}。'
        "要求：1. 共生成 3 道题；2. 每题 4 个选项，且只有一个正确答案；"
        "3. answer_index 是 0 到 3 的整数，表示正确选项在 options 中的下标；"
        "4. explanation 用简洁中文说明为什么正确；5. 只输出 JSON。"
    )
    user = (
        f"知识点：{kp_name.strip()}\n"
        f"知识点说明：{description.strip() or '无'}\n"
        f"请出 {count} 道难度适中的练习题。"
    )
    parsed = call_json(system, user, PracticeSetOut, max_tokens=2400, temperature=0.25)
    return {
        "knowledge_point": kp_name.strip(),
        "questions": [question.model_dump() for question in parsed.questions],
        "source": "ai",
    }


def build_review_snapshot(
    *,
    framework: dict[str, Any] | None,
    exam: dict[str, Any] | None,
    wrong_numbers_text: str,
    practice: dict[str, Any] | None,
) -> dict[str, Any]:
    """Create a portable JSON snapshot of the current review session."""

    return {
        "version": SNAPSHOT_VERSION,
        "framework": framework,
        "exam": exam,
        "wrong_numbers_text": wrong_numbers_text,
        "practice": practice,
    }


def parse_review_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a saved snapshot and rebuild the derived review data."""

    if not isinstance(payload, dict):
        raise ReviewInputError("存档格式不正确：应该是一个 JSON 对象。")
    if payload.get("version") != SNAPSHOT_VERSION:
        raise ReviewInputError("不支持的存档版本，可能来自另一个版本的应用。")

    try:
        raw_framework = payload.get("framework")
        framework = (
            normalize_framework(FrameworkOut.model_validate(raw_framework))
            if raw_framework is not None
            else None
        )
        raw_exam = payload.get("exam")
        exam = (
            ExamOut.model_validate(raw_exam).model_dump()
            if raw_exam is not None
            else None
        )
    except ValidationError as exc:
        raise ReviewInputError("存档里的知识框架或试卷数据结构不正确。") from exc

    wrong_text = payload.get("wrong_numbers_text", "")
    if not isinstance(wrong_text, str):
        raise ReviewInputError("存档里的错题题号格式不正确。")

    wrong_numbers: set[int] = set()
    wrong_book: list[dict[str, Any]] = []
    weak_points: list[dict[str, Any]] = []
    if exam is not None:
        valid_numbers = {int(question["number"]) for question in exam["questions"]}
        wrong_numbers = parse_wrong_numbers(wrong_text, valid_numbers)
        wrong_book = make_wrong_book(exam, wrong_numbers)
        weak_points = analyze_weak_points(exam, wrong_numbers)

    raw_practice = payload.get("practice")
    practice: dict[str, Any] | None = None
    if raw_practice is not None:
        try:
            parsed_practice = PracticeSetOut.model_validate(raw_practice)
        except ValidationError as exc:
            raise ReviewInputError("存档里的练习数据结构不正确。") from exc
        source = raw_practice.get("source", "sample") if isinstance(raw_practice, dict) else "sample"
        if source not in {"ai", "sample"}:
            source = "sample"
        practice = {
            "knowledge_point": parsed_practice.knowledge_point,
            "questions": [question.model_dump() for question in parsed_practice.questions],
            "source": source,
        }

    if framework is None and exam is None and practice is None:
        raise ReviewInputError("存档里没有可恢复的数据。")

    return {
        "framework": framework,
        "exam": exam,
        "wrong_numbers": wrong_numbers,
        "wrong_numbers_text": wrong_text,
        "wrong_book": wrong_book,
        "weak_points": weak_points,
        "practice": practice,
    }


def framework_to_markdown(framework: dict[str, Any] | None) -> str:
    if not framework:
        return ""
    lines = [f"# {framework.get('title', '知识框架')}", ""]
    for chapter in framework.get("chapters", []):
        lines.append(f"## {chapter.get('title', '未命名章节')}")
        if chapter.get("summary"):
            lines.extend(["", chapter["summary"]])
        for section in chapter.get("sections", []):
            lines.extend(["", f"### {section.get('title', '未命名小节')}"])
            for point in section.get("knowledge_points", []):
                description = point.get("description", "")
                lines.append(
                    f"- **{point.get('name', '')}**"
                    + (f"：{description}" if description else "")
                )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def wrong_book_to_markdown(
    wrong_book: list[dict[str, Any]], exam_title: str = ""
) -> str:
    lines = ["# 错题集"]
    if exam_title:
        lines.append(f"\n来源：{exam_title}")
    for question in wrong_book:
        lines.extend(
            [
                "",
                f"## 第 {question.get('number', '?')} 题 · "
                f"{question.get('knowledge_point', '未分类')}",
                "",
                f"**题目**：{question.get('stem', '')}",
            ]
        )
        for index, option in enumerate(question.get("options") or []):
            lines.append(f"- {chr(ord('A') + index)}. {option}")
        lines.extend(
            [
                "",
                f"**标准答案**：{question.get('answer', '未知')}",
                "",
                f"**详解**：{question.get('explanation') or '暂无解析。'}",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def practice_to_markdown(practice: dict[str, Any] | None) -> str:
    if not practice:
        return ""
    source = "AI 生成，请核对" if practice.get("source") == "ai" else "示例题"
    lines = [
        f"# 强化练习：{practice.get('knowledge_point', '')}",
        "",
        f"来源：{source}",
    ]
    for index, question in enumerate(practice.get("questions", []), start=1):
        lines.extend(["", f"## {index}. {question.get('stem', '')}"])
        for option_index, option in enumerate(question.get("options", [])):
            lines.append(f"- {chr(ord('A') + option_index)}. {option}")
        answer_index = int(question.get("answer_index", 0))
        lines.extend(
            [
                "",
                f"**答案**：{chr(ord('A') + answer_index)}",
                "",
                f"**解析**：{question.get('explanation') or '暂无解析。'}",
            ]
        )
    return "\n".join(lines).strip() + "\n"
