"""Streamlit UI for the textbook → wrong book → targeted practice loop."""

from __future__ import annotations

import hashlib
import json
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from core.ingest import IngestError, extract_text_from_upload, truncate_text
from core.llm import LLMError
from core.review import (
    ReviewInputError,
    analyze_weak_points,
    build_review_snapshot,
    flatten_knowledge_points,
    framework_to_markdown,
    generate_framework_with_ai,
    generate_practice_with_ai,
    grade_exam_answers,
    make_wrong_book,
    parse_exam_with_ai,
    parse_review_snapshot,
    parse_wrong_numbers,
    practice_to_markdown,
    sample_book_text,
    sample_exam,
    sample_framework,
    sample_practice,
    sample_wrong_numbers,
    wrong_book_to_markdown,
)
from core.textbook import chunk_textbook, find_evidence
from core.tutor import llm_available

FRAMEWORK_MAX_CHARS = 8000
EXAM_MAX_CHARS = 8000
AUTO_GRADE_STATUS_LABELS = {
    "correct": "答对",
    "wrong": "答错",
    "uncertain": "需人工确认",
    "unanswered": "未作答",
    "no_answer": "标准答案未知",
}


def _init_state() -> None:
    defaults = {
        "rv_framework": None,
        "rv_framework_text": "",
        "rv_framework_error": "",
        "rv_framework_upload_hash": None,
        "rv_exam": None,
        "rv_exam_text": "",
        "rv_exam_error": "",
        "rv_exam_upload_hash": None,
        "rv_wrong_numbers": set(),
        "rv_wrong_numbers_text": "",
        "rv_wrong_book": [],
        "rv_weak_points": [],
        "rv_practice": None,
        "rv_practice_results": {},
        "rv_practice_error": "",
        "rv_restore_error": "",
        "rv_my_answers_text": "",
        "rv_auto_grade_results": [],
        "rv_auto_grade_error": "",
        "rv_book_text": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _set_practice(data: dict | None) -> None:
    st.session_state["rv_practice_results"] = {}
    st.session_state["rv_practice_error"] = ""
    if data is None:
        st.session_state["rv_practice"] = None
        return
    practice = dict(data)
    practice["id"] = uuid.uuid4().hex[:8]
    st.session_state["rv_practice"] = practice


def _clear_exam_analysis(*, clear_wrong_text: bool = False) -> None:
    st.session_state["rv_wrong_numbers"] = set()
    st.session_state["rv_wrong_book"] = []
    st.session_state["rv_weak_points"] = []
    st.session_state["rv_practice"] = None
    st.session_state["rv_practice_results"] = {}
    st.session_state["rv_practice_error"] = ""
    st.session_state["rv_my_answers_text"] = ""
    st.session_state["rv_auto_grade_results"] = []
    st.session_state["rv_auto_grade_error"] = ""
    if clear_wrong_text:
        st.session_state["rv_wrong_numbers_text"] = ""
    st.session_state.pop("rv_practice_kp", None)


def _apply_restored_snapshot(restored: dict) -> None:
    st.session_state["rv_framework"] = restored["framework"]
    st.session_state["rv_framework_error"] = ""
    st.session_state["rv_exam"] = restored["exam"]
    st.session_state["rv_exam_error"] = ""
    st.session_state["rv_wrong_numbers"] = restored["wrong_numbers"]
    st.session_state["rv_wrong_numbers_text"] = restored["wrong_numbers_text"]
    st.session_state["rv_wrong_book"] = restored["wrong_book"]
    st.session_state["rv_weak_points"] = restored["weak_points"]
    st.session_state["rv_practice_error"] = ""
    st.session_state["rv_restore_error"] = ""
    st.session_state["rv_my_answers_text"] = ""
    st.session_state["rv_auto_grade_results"] = []
    st.session_state["rv_auto_grade_error"] = ""
    st.session_state["rv_book_text"] = restored.get("book_text", "")

    practice = restored["practice"]
    if practice is not None:
        _set_practice(practice)
        st.session_state["rv_practice_kp"] = practice.get("knowledge_point", "")
    else:
        st.session_state["rv_practice"] = None
        st.session_state["rv_practice_results"] = {}
        st.session_state.pop("rv_practice_kp", None)


def _load_full_sample() -> None:
    framework = sample_framework()
    exam = sample_exam()
    wrong_numbers = sample_wrong_numbers()
    weak_points = analyze_weak_points(exam, wrong_numbers)

    st.session_state["rv_framework"] = framework
    st.session_state["rv_framework_error"] = ""
    st.session_state["rv_exam"] = exam
    st.session_state["rv_exam_error"] = ""
    st.session_state["rv_wrong_numbers"] = wrong_numbers
    st.session_state["rv_wrong_numbers_text"] = ", ".join(
        str(number) for number in sorted(wrong_numbers)
    )
    st.session_state["rv_wrong_book"] = make_wrong_book(exam, wrong_numbers)
    st.session_state["rv_weak_points"] = weak_points
    st.session_state["rv_practice_error"] = ""
    st.session_state["rv_practice_results"] = {}
    st.session_state["rv_practice"] = None
    st.session_state["rv_my_answers_text"] = ""
    st.session_state["rv_auto_grade_results"] = []
    st.session_state["rv_auto_grade_error"] = ""
    st.session_state["rv_book_text"] = sample_book_text()

    if weak_points:
        kp_name = weak_points[0]["knowledge_point"]
        practice = sample_practice(kp_name)
        if practice:
            st.session_state["rv_practice_kp"] = kp_name
            _set_practice(practice)


def _handle_upload(
    uploaded,
    *,
    hash_key: str,
    text_key: str,
    error_key: str,
    max_chars: int,
    full_text_key: str | None = None,
) -> None:
    if uploaded is None:
        return
    data = uploaded.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if st.session_state.get(hash_key) == digest:
        return
    st.session_state[hash_key] = digest
    try:
        with st.spinner("正在读取文件..."):
            text, pages = extract_text_from_upload(uploaded.name, data)
    except IngestError as exc:
        st.session_state[error_key] = str(exc)
        st.session_state[f"{text_key}_note"] = ""
        return
    if full_text_key:
        st.session_state[full_text_key] = text
    trimmed, was_truncated = truncate_text(text, max_chars)
    st.session_state[text_key] = trimmed
    st.session_state[error_key] = ""
    note = f"已读取 {pages} 页" if pages else f"已读取 {len(text)} 个字符"
    if was_truncated:
        note += f"；仅保留前 {max_chars} 个字符，较长内容建议分章节上传"
    st.session_state[f"{text_key}_note"] = note


def _render_framework_tab() -> None:
    st.markdown("### 1. 教材 → 知识框架")
    st.caption(
        "支持文字版 PDF、TXT、Markdown，或直接粘贴教材章节。"
        "AI 会按“章 → 节 → 知识点”提取结构；扫描版 PDF 暂不支持。"
    )

    uploaded = st.file_uploader(
        "上传教材/讲义",
        type=["pdf", "txt", "md"],
        key="rv_framework_upload",
    )
    _handle_upload(
        uploaded,
        hash_key="rv_framework_upload_hash",
        text_key="rv_framework_text",
        error_key="rv_framework_error",
        max_chars=FRAMEWORK_MAX_CHARS,
        full_text_key="rv_book_text",
    )
    note = st.session_state.get("rv_framework_text_note")
    if uploaded is not None and note:
        st.caption(note)

    st.text_area(
        "或者直接粘贴教材章节",
        key="rv_framework_text",
        height=220,
        placeholder="把一章教材的文字粘贴到这里，或在上方上传文件。",
    )
    st.caption(
        f"AI 只处理前 {FRAMEWORK_MAX_CHARS} 个字符；较长教材建议按章节处理。"
    )

    text = str(st.session_state.get("rv_framework_text", ""))
    columns = st.columns(2)
    with columns[0]:
        generate_clicked = st.button(
            "AI 生成知识框架",
            type="primary",
            key="rv_generate_framework",
            disabled=not llm_available() or not text.strip(),
            help="需要配置 LLM_API_KEY；也可以先加载内置示例。",
        )
    with columns[1]:
        sample_clicked = st.button(
            "使用内置示例框架",
            key="rv_sample_framework",
        )

    if generate_clicked:
        st.session_state["rv_framework_error"] = ""
        title = (
            uploaded.name.rsplit(".", 1)[0]
            if uploaded is not None
            else "导入的教材章节"
        )
        with st.spinner("AI 正在整理知识框架..."):
            try:
                framework = generate_framework_with_ai(text, title)
            except (LLMError, ReviewInputError) as exc:
                st.session_state["rv_framework_error"] = str(exc)
            else:
                st.session_state["rv_framework"] = framework
                if uploaded is None:
                    st.session_state["rv_book_text"] = text

    if sample_clicked:
        st.session_state["rv_framework"] = sample_framework()
        st.session_state["rv_book_text"] = sample_book_text()
        st.session_state["rv_framework_error"] = ""

    if st.session_state.get("rv_framework_error"):
        st.error(st.session_state["rv_framework_error"])

    framework = st.session_state.get("rv_framework")
    if not framework:
        st.info("还没有知识框架。上传/粘贴章节后用 AI 生成，或点击示例。")
        return

    kps = flatten_knowledge_points(framework)
    st.markdown(f"#### {framework.get('title', '知识框架')}")
    st.caption(f"共 {len(framework.get('chapters', []))} 章、{len(kps)} 个知识点")
    for chapter_index, chapter in enumerate(framework.get("chapters", [])):
        with st.expander(chapter.get("title", "未命名章节"), expanded=chapter_index == 0):
            if chapter.get("summary"):
                st.caption(chapter["summary"])
            for section in chapter.get("sections", []):
                st.markdown(f"**{section.get('title', '未命名小节')}**")
                for point in section.get("knowledge_points", []):
                    st.markdown(
                        f"- **{point.get('name', '')}**：{point.get('description', '')}"
                    )
    st.download_button(
        "下载知识框架（Markdown）",
        data=framework_to_markdown(framework),
        file_name="knowledge_framework.md",
        mime="text/markdown",
        key="rv_download_framework",
    )


def _render_exam_tab() -> None:
    st.markdown("### 2. 试卷/作业 → 错题集")
    st.caption(
        "支持文字版 PDF、TXT、Markdown，或直接粘贴题目。"
        "请尽量把参考答案、解析一起放进文本，否则 AI 会把答案标为“未知”。"
    )

    uploaded = st.file_uploader(
        "上传试卷/作业",
        type=["pdf", "txt", "md"],
        key="rv_exam_upload",
    )
    _handle_upload(
        uploaded,
        hash_key="rv_exam_upload_hash",
        text_key="rv_exam_text",
        error_key="rv_exam_error",
        max_chars=EXAM_MAX_CHARS,
    )
    note = st.session_state.get("rv_exam_text_note")
    if uploaded is not None and note:
        st.caption(note)

    st.text_area(
        "或者直接粘贴试卷/作业（建议连同答案和解析）",
        key="rv_exam_text",
        height=240,
        placeholder="题目、选项、参考答案和解析可以一起粘贴。",
    )
    st.caption(f"AI 只处理前 {EXAM_MAX_CHARS} 个字符。")

    text = str(st.session_state.get("rv_exam_text", ""))
    parse_clicked = st.button(
        "AI 解析试卷",
        type="primary",
        key="rv_parse_exam",
        disabled=not llm_available() or not text.strip(),
        help="先解析出题目和答案，再填写错题题号。",
    )

    if parse_clicked:
        with st.spinner("AI 正在解析试卷..."):
            try:
                exam = parse_exam_with_ai(
                    text,
                    framework=st.session_state.get("rv_framework"),
                )
            except (LLMError, ReviewInputError) as exc:
                st.session_state["rv_exam_error"] = str(exc)
            else:
                st.session_state["rv_exam"] = exam
                st.session_state["rv_exam_error"] = ""
                _clear_exam_analysis(clear_wrong_text=True)

    exam = st.session_state.get("rv_exam")
    if exam:
        st.markdown(f"#### {exam.get('title', '导入的试卷')}")
        questions = exam.get("questions", [])
        st.caption(f"已解析 {len(questions)} 道题")
        if any(question.get("answer") == "未知" for question in questions):
            st.warning(
                "有题目的参考答案是“未知”。建议把答案补进试卷文本后重新解析，"
                "否则这些题无法生成可靠详解。"
            )
        table = pd.DataFrame(
            [
                {
                    "题号": question.get("number", ""),
                    "知识点": question.get("knowledge_point", "未分类"),
                    "答案": question.get("answer", "未知"),
                    "题干": question.get("stem", ""),
                }
                for question in questions
            ]
        )
        with st.expander("查看解析出的题目", expanded=True):
            st.dataframe(table, hide_index=True)

        with st.expander(
            "自动判错（可选）",
            expanded=bool(
                st.session_state.get("rv_auto_grade_results")
                or st.session_state.get("rv_auto_grade_error")
            ),
        ):
            st.caption(
                "把你的答案按行粘贴，例如 `1. A`、`2. √5`。"
                "自动判分仅作参考，较长的文字题会标为“需人工确认”。"
            )
            st.text_area(
                "我的答案",
                key="rv_my_answers_text",
                height=120,
                placeholder="1. A\n2. √5\n3. 旋转抛物面",
            )
            answers_text = str(st.session_state.get("rv_my_answers_text", ""))
            auto_grade_clicked = st.button(
                "按我的答案判分",
                key="rv_auto_grade",
                disabled=not answers_text.strip(),
            )
            if auto_grade_clicked:
                try:
                    grade_result = grade_exam_answers(exam, answers_text)
                except ReviewInputError as exc:
                    st.session_state["rv_auto_grade_error"] = str(exc)
                    st.session_state["rv_auto_grade_results"] = []
                else:
                    st.session_state["rv_auto_grade_error"] = ""
                    st.session_state["rv_auto_grade_results"] = grade_result["rows"]
                    st.session_state["rv_wrong_numbers_text"] = ", ".join(
                        str(number) for number in grade_result["wrong_numbers"]
                    )

            if st.session_state.get("rv_auto_grade_error"):
                st.error(st.session_state["rv_auto_grade_error"])

            auto_grade_rows = st.session_state.get("rv_auto_grade_results", [])
            if auto_grade_rows:
                status_counts: dict[str, int] = {}
                for row in auto_grade_rows:
                    status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
                summary = (
                    f"答对 {status_counts.get('correct', 0)} 题 · "
                    f"答错 {status_counts.get('wrong', 0)} 题 · "
                    f"需人工确认 {status_counts.get('uncertain', 0)} 题 · "
                    f"未作答 {status_counts.get('unanswered', 0)} 题"
                )
                if status_counts.get("no_answer"):
                    summary += f" · 标准答案未知 {status_counts['no_answer']} 题"
                st.caption(summary)
                auto_table = pd.DataFrame(
                    [
                        {
                            "题号": row["number"],
                            "知识点": row["knowledge_point"],
                            "我的答案": row["my_answer"] or "（未作答）",
                            "标准答案": row["standard_answer"],
                            "判定": AUTO_GRADE_STATUS_LABELS.get(
                                row["status"], row["status"]
                            ),
                        }
                        for row in auto_grade_rows
                    ]
                )
                st.dataframe(auto_table, hide_index=True)
                st.caption(
                    "只有判定为“答错”的题号会自动填进下方错题题号；"
                    "“需人工确认”的题请自己判断。"
                )

        wrong_text = st.text_input(
            "错题题号",
            key="rv_wrong_numbers_text",
            placeholder="例如 2, 5, 6-8",
            help="只填写做错的题号；没有列出的题按答对统计。",
        )
        st.caption("未列出的题默认按答对统计；只需填写错题题号。")
        update_clicked = st.button(
            "生成/更新错题集",
            key="rv_update_exam",
            disabled=not wrong_text.strip(),
        )
        if update_clicked:
            valid_numbers = {int(question.get("number", 0)) for question in questions}
            try:
                wrong_numbers = parse_wrong_numbers(wrong_text, valid_numbers)
            except ReviewInputError as exc:
                st.session_state["rv_exam_error"] = str(exc)
            else:
                st.session_state["rv_exam_error"] = ""
                st.session_state["rv_wrong_numbers"] = wrong_numbers
                st.session_state["rv_wrong_book"] = make_wrong_book(exam, wrong_numbers)
                st.session_state["rv_weak_points"] = analyze_weak_points(
                    exam, wrong_numbers
                )
                st.session_state["rv_practice"] = None
                st.session_state["rv_practice_results"] = {}
                st.session_state["rv_practice_error"] = ""
                st.session_state.pop("rv_practice_kp", None)

    if st.session_state.get("rv_exam_error"):
        st.error(st.session_state["rv_exam_error"])

    wrong_book = st.session_state.get("rv_wrong_book", [])
    if wrong_book:
        st.markdown(f"#### 错题集（{len(wrong_book)} 题）")
        book_text = str(st.session_state.get("rv_book_text", ""))
        textbook_chunks = chunk_textbook(book_text) if book_text else ()
        if textbook_chunks:
            st.caption(
                "每道错题下方会从教材原文中自动检索相关段落，并标出页码，供核对。"
            )
        for question in wrong_book:
            title = (
                f"第 {question.get('number', '?')} 题 · "
                f"{question.get('knowledge_point', '未分类')}"
            )
            with st.expander(title):
                st.markdown(f"**题目**：{question.get('stem', '')}")
                options = question.get("options") or []
                if options:
                    for index, option in enumerate(options):
                        st.markdown(f"- {chr(ord('A') + index)}. {option}")
                st.markdown(f"**标准答案**：{question.get('answer', '未知')}")
                st.markdown(
                    f"**详解**：{question.get('explanation') or '暂无解析。'}"
                )
                if textbook_chunks:
                    query = " ".join(
                        [
                            str(question.get("stem", "")),
                            str(question.get("knowledge_point", "")),
                            str(question.get("answer", "")),
                        ]
                    )
                    evidence = find_evidence(query, textbook_chunks, limit=2)
                    if evidence:
                        st.markdown("**教材依据（自动检索）**")
                        for chunk in evidence:
                            label = (
                                f"第 {chunk.page} 页"
                                if chunk.page is not None
                                else "教材原文"
                            )
                            st.caption(label)
                            excerpt = (
                                chunk.text
                                if len(chunk.text) <= 280
                                else chunk.text[:280] + "…"
                            )
                            st.markdown(f"> {excerpt}")
                        st.caption("以上是自动检索到的教材原文片段，供核对，可能不完整。")
        exam_title = (exam or {}).get("title", "")
        st.download_button(
            "下载错题集（Markdown）",
            data=wrong_book_to_markdown(wrong_book, exam_title, textbook_chunks),
            file_name="wrong_questions.md",
            mime="text/markdown",
            key="rv_download_wrong_book",
        )


def _render_practice_tab() -> None:
    st.markdown("### 3. 薄弱点 → 强化练习")
    weak_points = st.session_state.get("rv_weak_points", [])
    if not weak_points:
        st.info("还没有薄弱点统计。请先在『试卷/作业 → 错题集』生成错题集，或加载完整示例。")
        return

    st.caption("按本次错题标记统计；没有标记为错题的题目默认按答对计算。")
    frame = pd.DataFrame(weak_points).sort_values(
        ["accuracy", "wrong"], ascending=[True, False]
    )
    chart_data = frame.head(12)
    chart = px.bar(
        chart_data,
        x="knowledge_point",
        y="accuracy",
        color="accuracy",
        color_continuous_scale="RdYlGn",
        range_color=[0, 1],
        hover_data={"wrong": True, "total": True, "accuracy": ":.0%"},
        labels={
            "knowledge_point": "知识点",
            "accuracy": "正确率",
            "wrong": "错题数",
            "total": "总题数",
        },
    )
    chart.update_layout(
        height=340,
        yaxis_range=[0, 1],
        yaxis_tickformat=".0%",
        xaxis_title="知识点",
        yaxis_title="正确率",
        margin=dict(l=10, r=10, t=50, b=0),
        coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    chart.update_xaxes(tickangle=-25)
    st.plotly_chart(chart, theme=None)
    st.caption("图中按正确率从低到高排列；最多显示前 12 个知识点。")

    with st.expander("查看各知识点统计"):
        display = frame.rename(
            columns={
                "knowledge_point": "知识点",
                "total": "总题数",
                "wrong": "错题数",
                "accuracy": "正确率",
            }
        ).copy()
        display["正确率"] = display["正确率"].map(lambda value: f"{value:.0%}")
        st.dataframe(display[["知识点", "总题数", "错题数", "正确率"]], hide_index=True)

    options = [item["knowledge_point"] for item in weak_points]
    if st.session_state.get("rv_practice_kp") not in options:
        st.session_state["rv_practice_kp"] = options[0]
    selected_kp = st.selectbox(
        "选择要强化的知识点",
        options=options,
        key="rv_practice_kp",
    )
    current = next(
        (item for item in weak_points if item["knowledge_point"] == selected_kp),
        None,
    )
    if current:
        st.caption(
            f"当前正确率 {current['accuracy']:.0%}"
            f"（{current['wrong']} / {current['total']} 题做错）"
        )

    flat_kps = flatten_knowledge_points(st.session_state.get("rv_framework"))
    description = next(
        (point["description"] for point in flat_kps if point["name"] == selected_kp),
        "",
    )
    sample_data = sample_practice(selected_kp)
    columns = st.columns(2)
    with columns[0]:
        generate_clicked = st.button(
            "AI 生成 3 道题",
            type="primary",
            key="rv_generate_practice",
            disabled=not llm_available(),
            help="需要配置 LLM_API_KEY。",
        )
    with columns[1]:
        sample_clicked = st.button(
            "加载示例练习",
            key="rv_sample_practice",
            disabled=sample_data is None,
        )

    if generate_clicked:
        st.session_state["rv_practice_error"] = ""
        with st.spinner("AI 正在出题..."):
            try:
                practice = generate_practice_with_ai(
                    selected_kp,
                    description=description,
                    count=3,
                )
            except (LLMError, ReviewInputError) as exc:
                st.session_state["rv_practice_error"] = str(exc)
            else:
                _set_practice(practice)

    if sample_clicked and sample_data is not None:
        _set_practice(sample_data)

    if st.session_state.get("rv_practice_error"):
        st.error(st.session_state["rv_practice_error"])

    practice = st.session_state.get("rv_practice")
    if not practice:
        if not llm_available():
            st.info(
                "当前没有配置 LLM_API_KEY，无法为任意知识点自动出题；"
                "如果该知识点有示例练习，可以点“加载示例练习”。"
            )
        else:
            st.info("点击上方按钮生成强化练习。")
        return

    source = practice.get("source")
    source_text = "AI 生成，请核对" if source == "ai" else "示例题"
    st.markdown(f"#### 强化练习：{practice.get('knowledge_point', '')}")
    st.caption(source_text)
    if source == "ai":
        st.warning("AI 生成的题目和解析可能有误，请检查后再使用。")
    st.download_button(
        "下载本次练习（含答案解析）",
        data=practice_to_markdown(practice),
        file_name="practice.md",
        mime="text/markdown",
        key="rv_download_practice",
    )

    practice_id = str(practice.get("id", "default"))
    questions = practice.get("questions", [])
    results = st.session_state.setdefault("rv_practice_results", {})
    for question_index, question in enumerate(questions):
        result_key = f"{practice_id}:{question_index}"
        form_key = f"rv_practice_form_{practice_id}_{question_index}"
        radio_key = f"rv_practice_radio_{practice_id}_{question_index}"
        st.markdown(f"**{question_index + 1}. {question.get('stem', '')}**")
        with st.form(form_key, clear_on_submit=False):
            options = question.get("options", [])
            selected = st.radio(
                "选择答案",
                options=list(range(len(options))),
                format_func=lambda value, opts=options: f"{chr(ord('A') + value)}. {opts[value]}",
                index=None,
                key=radio_key,
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("检查答案")

        if submitted:
            if selected is None:
                st.warning("请先选择一个选项。")
            else:
                results[result_key] = {
                    "selected": int(selected),
                    "correct": int(selected) == int(question.get("answer_index", -1)),
                }

        result = results.get(result_key)
        if result:
            if result["correct"]:
                st.success("回答正确！")
            else:
                st.error(
                    f"回答错误。正确答案是 "
                    f"{chr(ord('A') + int(question.get('answer_index', 0)))}。"
                )
            st.markdown(f"**解析**：{question.get('explanation') or '暂无解析。'}")

    if results:
        correct_count = sum(1 for item in results.values() if item.get("correct"))
        st.caption(f"本次已答对 {correct_count} 题 / 共 {len(questions)} 题。")


def render_review_center() -> None:
    _init_state()
    st.markdown("### 📚 复习中心")
    st.caption("教材 → 知识框架 → 试卷/错题 → 薄弱点 → 强化练习。")
    st.caption(
        "导入和解析的数据默认只在当前浏览器会话中；"
        "可以用下方“保存 / 恢复复习数据”下载 JSON 存档。"
    )

    sample_col, info_col = st.columns([1.1, 2.4])
    with sample_col:
        st.button(
            "加载完整示例流程",
            type="primary",
            key="rv_load_sample",
            on_click=_load_full_sample,
        )
    with info_col:
        st.caption("示例不消耗 API，用于直接体验整个复习闭环。")

    if llm_available():
        st.caption("AI 自动解析已启用。")
    else:
        st.info(
            "未检测到 LLM_API_KEY：自动解析书本/试卷和 AI 出题暂不可用。"
            "可以先加载完整示例体验流程；配置 Key 后再导入自己的材料。"
        )

    with st.expander("保存 / 恢复复习数据"):
        st.caption(
            "复习数据默认只在当前浏览器会话中。可以先下载存档，下次导入后恢复；"
            "恢复会覆盖当前会话里的知识框架、试卷、错题和练习。"
        )
        has_data = any(
            [
                st.session_state.get("rv_framework"),
                st.session_state.get("rv_exam"),
                st.session_state.get("rv_practice"),
                st.session_state.get("rv_book_text"),
            ]
        )
        snapshot = build_review_snapshot(
            framework=st.session_state.get("rv_framework"),
            exam=st.session_state.get("rv_exam"),
            wrong_numbers_text=str(st.session_state.get("rv_wrong_numbers_text", "")),
            practice=st.session_state.get("rv_practice"),
            book_text=str(st.session_state.get("rv_book_text", "")),
        )
        st.download_button(
            "下载复习存档（JSON）",
            data=json.dumps(snapshot, ensure_ascii=False, indent=2),
            file_name="review_session.json",
            mime="application/json",
            disabled=not has_data,
            key="rv_download_snapshot",
        )
        uploaded = st.file_uploader(
            "导入复习存档",
            type=["json"],
            key="rv_restore_upload",
        )
        restore_clicked = st.button(
            "恢复这份存档",
            key="rv_restore_snapshot",
            disabled=uploaded is None,
        )
        if restore_clicked:
            try:
                payload = json.loads(uploaded.getvalue().decode("utf-8"))
                restored = parse_review_snapshot(payload)
            except (UnicodeDecodeError, json.JSONDecodeError):
                st.session_state["rv_restore_error"] = "这是无效的 JSON 存档文件。"
            except ReviewInputError as exc:
                st.session_state["rv_restore_error"] = str(exc)
            else:
                _apply_restored_snapshot(restored)
        if st.session_state.get("rv_restore_error"):
            st.error(st.session_state["rv_restore_error"])

    framework_tab, exam_tab, practice_tab = st.tabs(
        ["知识框架", "试卷错题本", "薄弱点练习"]
    )
    with framework_tab:
        _render_framework_tab()
    with exam_tab:
        _render_exam_tab()
    with practice_tab:
        _render_practice_tab()
