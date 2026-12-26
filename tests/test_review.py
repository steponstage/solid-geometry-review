import pytest

from core import review
from core.review import (
    ExamOut,
    FrameworkOut,
    PracticeSetOut,
    ReviewInputError,
    analyze_weak_points,
    build_review_snapshot,
    flatten_knowledge_points,
    framework_to_markdown,
    generate_framework_with_ai,
    generate_practice_with_ai,
    make_wrong_book,
    parse_exam_with_ai,
    parse_review_snapshot,
    parse_wrong_numbers,
    practice_to_markdown,
    sample_exam,
    sample_framework,
    sample_practice,
    sample_wrong_numbers,
    wrong_book_to_markdown,
)


def test_sample_framework_has_ids_and_exam_matches_knowledge_points():
    framework = sample_framework()
    kps = flatten_knowledge_points(framework)
    names = {point["name"] for point in kps}
    assert [point["id"] for point in kps] == ["kp1", "kp2", "kp3", "kp4", "kp5", "kp6"]
    exam = sample_exam()
    assert all(question["knowledge_point"] in names for question in exam["questions"])


def test_sample_practice_valid_for_every_sample_knowledge_point():
    framework = sample_framework()
    for point in flatten_knowledge_points(framework):
        practice = sample_practice(point["name"])
        assert practice is not None
        assert practice["source"] == "sample"
        assert len(practice["questions"]) >= 1
        for question in practice["questions"]:
            assert 0 <= question["answer_index"] < len(question["options"])


def test_sample_wrong_book_and_weak_points():
    exam = sample_exam()
    wrong = sample_wrong_numbers()
    assert wrong == {2, 5, 6, 8}
    assert [question["number"] for question in make_wrong_book(exam, wrong)] == [2, 5, 6, 8]

    weak = analyze_weak_points(exam, wrong)
    by_name = {item["knowledge_point"]: item for item in weak}
    assert by_name["球面方程"]["accuracy"] == pytest.approx(0.5)
    assert by_name["平面方程"]["accuracy"] == pytest.approx(1.0)
    assert by_name["旋转曲面"]["accuracy"] == 0.0
    assert weak[0]["accuracy"] == 0.0


def test_wrong_numbers_parser_accepts_ranges_and_chinese_punctuation():
    assert parse_wrong_numbers("第2题、5-7") == {2, 5, 6, 7}
    assert parse_wrong_numbers("") == set()
    with pytest.raises(ReviewInputError):
        parse_wrong_numbers("2, abc")
    with pytest.raises(ReviewInputError):
        parse_wrong_numbers("2, 99", valid_numbers={1, 2, 3})


def test_practice_schema_accepts_letter_answers():
    parsed = PracticeSetOut.model_validate(
        {
            "knowledge_point": "测试",
            "questions": [
                {
                    "stem": "题干",
                    "options": ["A", "B", "C", "D"],
                    "answer_index": "B",
                    "explanation": "解析",
                }
            ],
        }
    )
    assert parsed.questions[0].answer_index == 1


def test_exam_schema_normalizes_missing_answer():
    parsed = ExamOut.model_validate(
        {
            "title": "测试",
            "questions": [
                {
                    "number": "第1题",
                    "stem": "题干",
                    "options": None,
                    "answer": None,
                    "explanation": None,
                    "knowledge_point": None,
                }
            ],
        }
    )
    question = parsed.questions[0]
    assert question.number == 1
    assert question.answer == "未知"
    assert question.options == []
    assert question.knowledge_point == "未分类"


def test_generate_framework_prompt_call(monkeypatch):
    calls = {}

    def fake_call_json(system, user, model, **kwargs):
        calls["system"] = system
        calls["user"] = user
        calls["model"] = model
        return FrameworkOut.model_validate(
            {
                "title": "测试框架",
                "chapters": [
                    {
                        "title": "第 1 章",
                        "summary": "概括",
                        "sections": [
                            {
                                "title": "1.1",
                                "knowledge_points": [{"name": "知识点", "description": "说明"}],
                            }
                        ],
                    }
                ],
            }
        )

    monkeypatch.setattr(review, "call_json", fake_call_json)
    result = generate_framework_with_ai("这是一段足够长的教材文本，用来测试提示词。" * 3, "测试书")
    assert result["title"] == "测试框架"
    assert calls["model"] is FrameworkOut
    assert "JSON" in calls["system"]
    assert "测试书" in calls["user"]


def test_parse_exam_prompt_call(monkeypatch):
    calls = {}

    def fake_call_json(system, user, model, **kwargs):
        calls["system"] = system
        calls["user"] = user
        calls["model"] = model
        return ExamOut.model_validate(
            {
                "title": "测试试卷",
                "questions": [
                    {
                        "number": 1,
                        "stem": "题干",
                        "options": [],
                        "answer": "答案",
                        "explanation": "解析",
                        "knowledge_point": "知识点",
                    }
                ],
            }
        )

    monkeypatch.setattr(review, "call_json", fake_call_json)
    framework = sample_framework()
    result = parse_exam_with_ai("这是一份足够长的试卷文本，用来测试解析提示词。" * 3, framework)
    assert result["questions"][0]["answer"] == "答案"
    assert calls["model"] is ExamOut
    assert "JSON" in calls["system"]
    assert "知识点" in calls["user"]


def test_generate_practice_prompt_call(monkeypatch):
    calls = {}

    def fake_call_json(system, user, model, **kwargs):
        calls["model"] = model
        calls["user"] = user
        return PracticeSetOut.model_validate(
            {
                "knowledge_point": "球面方程",
                "questions": [
                    {
                        "stem": "题干",
                        "options": ["A", "B", "C", "D"],
                        "answer_index": 0,
                        "explanation": "解析",
                    }
                ],
            }
        )

    monkeypatch.setattr(review, "call_json", fake_call_json)
    result = generate_practice_with_ai("球面方程", "说明", count=3)
    assert result["source"] == "ai"
    assert result["questions"][0]["answer_index"] == 0
    assert calls["model"] is PracticeSetOut
    assert "球面方程" in calls["user"]


def test_snapshot_roundtrip_rebuilds_derived_data():
    framework = sample_framework()
    exam = sample_exam()
    practice = sample_practice("球面方程")
    snapshot = build_review_snapshot(
        framework=framework,
        exam=exam,
        wrong_numbers_text="2, 5, 6, 8",
        practice=practice,
    )
    restored = parse_review_snapshot(snapshot)
    assert restored["framework"]["title"] == framework["title"]
    assert len(restored["exam"]["questions"]) == len(exam["questions"])
    assert restored["wrong_numbers"] == {2, 5, 6, 8}
    assert [question["number"] for question in restored["wrong_book"]] == [2, 5, 6, 8]
    assert restored["weak_points"] == analyze_weak_points(exam, {2, 5, 6, 8})
    assert restored["practice"]["knowledge_point"] == "球面方程"
    assert len(restored["practice"]["questions"]) == 2


def test_snapshot_rejects_wrong_version_or_bad_numbers():
    with pytest.raises(ReviewInputError):
        parse_review_snapshot({"version": 999})
    with pytest.raises(ReviewInputError):
        parse_review_snapshot(
            {
                "version": 1,
                "framework": None,
                "exam": sample_exam(),
                "wrong_numbers_text": "2, 99",
                "practice": None,
            }
        )


def test_markdown_exports_contain_content():
    framework = sample_framework()
    exam = sample_exam()
    wrong_book = make_wrong_book(exam, {2, 5, 6, 8})
    practice = sample_practice("球面方程")

    framework_md = framework_to_markdown(framework)
    assert "球面方程" in framework_md
    wrong_md = wrong_book_to_markdown(wrong_book, exam["title"])
    assert "错题集" in wrong_md
    assert "第 2 题" in wrong_md
    practice_md = practice_to_markdown(practice)
    assert "强化练习" in practice_md
    assert "答案" in practice_md
