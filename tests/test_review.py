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
    grade_exam_answers,
    make_wrong_book,
    parse_answer_sheet,
    parse_exam_with_ai,
    parse_review_snapshot,
    parse_wrong_numbers,
    practice_to_markdown,
    sample_exam,
    sample_book_text,
    sample_framework,
    sample_practice,
    sample_wrong_numbers,
    wrong_book_to_markdown,
)
from core.textbook import chunk_textbook, find_evidence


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
        book_text=sample_book_text(),
    )
    restored = parse_review_snapshot(snapshot)
    assert restored["framework"]["title"] == framework["title"]
    assert len(restored["exam"]["questions"]) == len(exam["questions"])
    assert restored["wrong_numbers"] == {2, 5, 6, 8}
    assert [question["number"] for question in restored["wrong_book"]] == [2, 5, 6, 8]
    assert restored["weak_points"] == analyze_weak_points(exam, {2, 5, 6, 8})
    assert restored["practice"]["knowledge_point"] == "球面方程"
    assert len(restored["practice"]["questions"]) == 2
    assert "球面标准方程" in restored["book_text"]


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
    wrong_md = wrong_book_to_markdown(
        wrong_book,
        exam["title"],
        chunk_textbook(sample_book_text()),
    )
    assert "错题集" in wrong_md
    assert "第 2 题" in wrong_md
    assert "教材依据" in wrong_md
    assert "第 2 页" in wrong_md
    practice_md = practice_to_markdown(practice)
    assert "强化练习" in practice_md
    assert "答案" in practice_md


def test_parse_answer_sheet_formats_and_errors():
    parsed = parse_answer_sheet("1. A\n第2题：√5\n3、-4\n4 -1")
    assert parsed == {1: "A", 2: "√5", 3: "-4", 4: "-1"}
    with pytest.raises(ReviewInputError):
        parse_answer_sheet("A B C")
    with pytest.raises(ReviewInputError):
        parse_answer_sheet("1. A\n1. B")
    with pytest.raises(ReviewInputError):
        parse_answer_sheet("1. A", valid_numbers={2})


def test_grade_exam_answers_marks_correct_answers():
    exam = sample_exam()
    answers = """1. 2
2. sqrt(5)
3. [2,-1,1]
4. 0,0,-4
5. 开口向上的旋转抛物面
6. 圆柱面
7. 正六边形
8. 3*sqrt(3)
"""
    result = grade_exam_answers(exam, answers)
    assert {row["status"] for row in result["rows"]} == {"correct"}
    assert result["wrong_numbers"] == []
    assert result["uncertain_numbers"] == []


def test_grade_exam_answers_marks_wrong_and_uncertain():
    exam = sample_exam()
    answers = """1. 3
2. √5
3. (2, 1, 1)
4. (0, 0, -4)
5. 圆锥面
6. 这是一个双曲抛物面，和题目说的曲面完全不同
7. 正六边形
8. 2√3
"""
    result = grade_exam_answers(exam, answers)
    by_number = {row["number"]: row["status"] for row in result["rows"]}
    assert by_number[1] == "wrong"
    assert by_number[2] == "correct"
    assert by_number[3] == "wrong"
    assert by_number[4] == "correct"
    assert by_number[5] == "wrong"
    assert by_number[6] == "uncertain"
    assert by_number[7] == "correct"
    assert by_number[8] == "wrong"
    assert result["wrong_numbers"] == [1, 3, 5, 8]
    assert result["uncertain_numbers"] == [6]


def test_grade_exam_answers_maps_multiple_choice_options():
    exam = {
        "title": "选择题",
        "questions": [
            {
                "number": 1,
                "stem": "x^2+y^2=1 表示什么？",
                "options": ["球面", "圆柱面", "圆锥面"],
                "answer": "B",
                "explanation": "",
                "knowledge_point": "柱面",
            }
        ],
    }
    assert grade_exam_answers(exam, "1. 圆柱面")["rows"][0]["status"] == "correct"
    assert grade_exam_answers(exam, "1. 圆锥面")["rows"][0]["status"] == "wrong"
    assert grade_exam_answers(exam, "1. 不确定")["rows"][0]["status"] == "uncertain"


def test_sample_book_evidence_matches_sample_exam_pages():
    chunks = chunk_textbook(sample_book_text())
    expected_pages = {1: 2, 2: 2, 3: 1, 4: 1, 5: 3, 6: 3, 7: 4, 8: 4}
    for question in sample_exam()["questions"]:
        query = " ".join(
            [
                question["stem"],
                question["knowledge_point"],
                question["answer"],
            ]
        )
        evidence = find_evidence(query, chunks, limit=1)
        assert evidence, question["number"]
        assert evidence[0].page == expected_pages[question["number"]]
