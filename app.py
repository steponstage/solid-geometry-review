"""Streamlit app: explore cube sections, take a quiz and review records."""

from __future__ import annotations

import random

import pandas as pd
import plotly.express as px
import streamlit as st

from core.geometry import (
    format_plane_equation,
    normal_from_angles,
    section_from_angles,
    support,
)
from core.presets import (
    DEFAULT_PRESET_ID,
    PRESETS,
    PRESETS_BY_ID,
    QUIZ_PRESETS,
    Preset,
)
from core.storage import get_attempts, record_attempt
from core.tutor import explain_section, llm_available
from core.visualize import build_figure

st.set_page_config(
    page_title="空间截面 · 立体几何复习器",
    page_icon="🧊",
    layout="wide",
)


def _init_state() -> None:
    if "theta_deg" not in st.session_state:
        preset = PRESETS_BY_ID[DEFAULT_PRESET_ID]
        st.session_state["theta_deg"] = preset.theta_deg
        st.session_state["phi_deg"] = preset.phi_deg
        st.session_state["plane_t"] = preset.t
    st.session_state.setdefault("show_section", True)
    st.session_state.setdefault("explore_ai_text", "")
    st.session_state.setdefault("explore_ai_source", "")
    st.session_state.setdefault("explore_ai_notice", "")

    st.session_state.setdefault("quiz_round", 0)
    st.session_state.setdefault("quiz_preset_id", None)
    st.session_state.setdefault("quiz_revealed", False)
    st.session_state.setdefault("quiz_recorded", False)
    st.session_state.setdefault("quiz_guess", None)
    st.session_state.setdefault("quiz_correct", None)
    st.session_state.setdefault("quiz_ai_text", "")
    st.session_state.setdefault("quiz_ai_source", "")
    st.session_state.setdefault("quiz_ai_notice", "")


def _clear_explore_ai() -> None:
    st.session_state["explore_ai_text"] = ""
    st.session_state["explore_ai_source"] = ""
    st.session_state["explore_ai_notice"] = ""


def _apply_preset(preset: Preset) -> None:
    st.session_state["theta_deg"] = preset.theta_deg
    st.session_state["phi_deg"] = preset.phi_deg
    st.session_state["plane_t"] = preset.t
    st.session_state["show_section"] = True
    _clear_explore_ai()


def _new_quiz_question() -> None:
    current_id = st.session_state.get("quiz_preset_id")
    candidates = [preset for preset in QUIZ_PRESETS if preset.id != current_id]
    chosen = random.choice(candidates or list(QUIZ_PRESETS))
    st.session_state["quiz_round"] = int(st.session_state.get("quiz_round", 0)) + 1
    st.session_state["quiz_preset_id"] = chosen.id
    st.session_state["quiz_revealed"] = False
    st.session_state["quiz_recorded"] = False
    st.session_state["quiz_guess"] = None
    st.session_state["quiz_correct"] = None
    st.session_state["quiz_ai_text"] = ""
    st.session_state["quiz_ai_source"] = ""
    st.session_state["quiz_ai_notice"] = ""


def _explanation_caption(source: str, notice: str | None) -> None:
    if source == "ai":
        st.caption("由 AI 生成，仅供理解参考；几何结论以程序计算为准。")
    else:
        st.caption(notice or "本地规则讲解（未配置大模型）。")


def _render_explore() -> None:
    left, right = st.columns([1.65, 1.0])
    theta = float(st.session_state["theta_deg"])
    phi = float(st.session_state["phi_deg"])
    position = float(st.session_state["plane_t"])
    show_section = bool(st.session_state["show_section"])

    section = section_from_angles(theta, phi, position)
    normal = normal_from_angles(theta, phi)
    offset = position * support(normal)

    with left:
        figure = build_figure(
            section,
            show_section=show_section,
            uirevision="explore",
        )
        st.plotly_chart(
            figure,
            theme=None,
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            },
        )
        st.caption("拖动模型旋转，滚轮缩放；橙色是切割平面，红色是截面。")

    with right:
        st.markdown("##### 典型截面")
        for row_start in range(0, len(PRESETS), 2):
            row = PRESETS[row_start : row_start + 2]
            columns = st.columns(2)
            for column, preset in zip(columns, row):
                column.button(
                    preset.label,
                    key=f"preset_{preset.id}",
                    help=preset.note,
                    on_click=_apply_preset,
                    args=(preset,),
                    width="stretch",
                )

        st.markdown("##### 调整平面")
        st.slider(
            "法向量倾角 θ / °",
            min_value=0.0,
            max_value=180.0,
            step=None,
            format="%.2f",
            key="theta_deg",
            on_change=_clear_explore_ai,
            help="0° 时法向量竖直向上；90° 时法向量水平。",
        )
        st.slider(
            "方位角 φ / °",
            min_value=0.0,
            max_value=360.0,
            step=None,
            format="%.2f",
            key="phi_deg",
            on_change=_clear_explore_ai,
            help="决定水平方向上平面朝哪边倾斜。",
        )
        st.slider(
            "平面位置 t",
            min_value=-0.98,
            max_value=0.98,
            step=None,
            format="%.2f",
            key="plane_t",
            on_change=_clear_explore_ai,
            help="0 过正方体中心；越接近 ±0.98 越靠近顶点或棱。",
        )
        st.checkbox("显示截面与答案", key="show_section")
        st.caption(f"平面方程：{format_plane_equation(normal, offset)}")

        with st.container(border=True):
            if show_section:
                if section.sides < 3:
                    st.markdown(f"**{section.shape_name}**")
                    st.caption("当前平面没有形成有效的多边形截面。")
                else:
                    st.markdown(f"**{section.shape_name}**")
                    st.caption(
                        f"{section.sides} 条边 · 面积约 {section.area:.2f}（棱长为 2）"
                    )
            else:
                st.info("截面与答案已隐藏。先自己判断，再勾选上方选项验证。")

            button_label = "AI 讲一讲" if llm_available() else "本地讲一讲"
            if st.button(
                button_label,
                key="explore_ai_button",
                disabled=not show_section or section.sides < 3,
            ):
                with st.spinner("正在生成讲解..."):
                    explanation = explain_section(section)
                st.session_state["explore_ai_text"] = explanation.text
                st.session_state["explore_ai_source"] = explanation.source
                st.session_state["explore_ai_notice"] = explanation.error or ""

            if show_section and st.session_state["explore_ai_text"]:
                st.markdown(st.session_state["explore_ai_text"])
                _explanation_caption(
                    st.session_state["explore_ai_source"],
                    st.session_state["explore_ai_notice"],
                )


def _render_quiz() -> None:
    quiz_round = int(st.session_state["quiz_round"])
    quiz_preset_id = st.session_state["quiz_preset_id"]

    if not quiz_preset_id:
        st.markdown(
            "先看一个**不显示截面**的 3D 模型，判断平面截正方体得到几边形，再提交答案。"
        )
        st.caption("提示：一般位置的平面，截面边数等于它切到的正方体面数；经过顶点或棱时要小心重合。")
        st.button("开始练习", type="primary", key="quiz_start", on_click=_new_quiz_question)
        return

    preset = PRESETS_BY_ID[quiz_preset_id]
    section = section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)
    revealed = bool(st.session_state["quiz_revealed"])

    left, right = st.columns([1.6, 1.0])
    with left:
        figure = build_figure(
            section,
            show_section=revealed,
            uirevision=f"quiz-{quiz_round}",
        )
        st.plotly_chart(
            figure,
            theme=None,
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            },
        )
        st.caption("橙色平面正在切这个正方体。先自己判断，再看答案。")

    with right:
        st.markdown(f"##### 第 {quiz_round} 题")
        st.markdown("这个平面截正方体，截面是几边形？")
        radio_key = f"quiz_guess_{quiz_round}"
        st.radio(
            "选择你的判断",
            options=[3, 4, 5, 6],
            format_func=lambda value: {
                3: "三角形（3 条边）",
                4: "四边形（4 条边）",
                5: "五边形（5 条边）",
                6: "六边形（6 条边）",
            }[value],
            index=None,
            key=radio_key,
            disabled=revealed,
            label_visibility="collapsed",
        )

        if not revealed:
            with st.expander("提示（不直接给答案）"):
                st.write(
                    "先看看平面切到了正方体的哪些面；每条交线会给截面贡献一条边。"
                    "如果平面经过顶点或棱，边界会在这些位置合并，要小心重复计数。"
                )
            if st.button(
                "提交答案",
                type="primary",
                key=f"quiz_submit_{quiz_round}",
            ):
                selected = st.session_state.get(radio_key)
                if selected is None:
                    st.warning("请先选择一个选项。")
                elif not st.session_state["quiz_recorded"]:
                    actual_sides = section.sides
                    correct = int(selected) == actual_sides
                    record_attempt(
                        actual_sides=actual_sides,
                        guess_sides=int(selected),
                        actual_shape=section.shape_name,
                        preset_id=preset.id,
                    )
                    st.session_state["quiz_guess"] = int(selected)
                    st.session_state["quiz_correct"] = correct
                    st.session_state["quiz_revealed"] = True
                    st.session_state["quiz_recorded"] = True
                    st.rerun()
            st.button(
                "换一题",
                key=f"quiz_skip_{quiz_round}",
                on_click=_new_quiz_question,
            )
        else:
            if st.session_state["quiz_correct"]:
                st.success(f"答对了！截面是{section.shape_name}（{section.sides} 条边）。")
            else:
                st.error(
                    f"这次没猜中。截面是{section.shape_name}"
                    f"（{section.sides} 条边）。"
                )
            st.caption(f"这个例子：{preset.note}（平面 {preset.equation}）。")
            st.markdown("下面的图已经显示截面，可以旋转核对。")

            button_label = "AI 讲一讲" if llm_available() else "本地讲一讲"
            if st.button(
                button_label,
                key=f"quiz_ai_{quiz_round}",
            ):
                with st.spinner("正在生成讲解..."):
                    explanation = explain_section(section)
                st.session_state["quiz_ai_text"] = explanation.text
                st.session_state["quiz_ai_source"] = explanation.source
                st.session_state["quiz_ai_notice"] = explanation.error or ""

            if st.session_state["quiz_ai_text"]:
                st.markdown(st.session_state["quiz_ai_text"])
                _explanation_caption(
                    st.session_state["quiz_ai_source"],
                    st.session_state["quiz_ai_notice"],
                )

            st.button(
                "下一题",
                type="primary",
                key=f"quiz_next_{quiz_round}",
                on_click=_new_quiz_question,
            )


def _render_records() -> None:
    attempts = get_attempts()
    if attempts.empty:
        st.info("还没有作答记录。去『猜一猜』做几道题吧。")
        return

    total = len(attempts)
    correct = int(attempts["correct"].sum())
    accuracy = correct / total if total else 0.0

    metric_columns = st.columns(3)
    metric_columns[0].metric("作答次数", total)
    metric_columns[1].metric("答对", correct)
    metric_columns[2].metric("正确率", f"{accuracy:.0%}")

    summary = (
        attempts.groupby("actual_shape", as_index=False)
        .agg(作答次数=("id", "count"), 正确率=("correct", "mean"))
        .rename(columns={"actual_shape": "截面形状"})
    )
    summary["正确率"] = summary["正确率"].round(3)
    summary = summary.sort_values(["正确率", "作答次数"], ascending=[True, False])

    chart = px.bar(
        summary,
        x="截面形状",
        y="正确率",
        text=summary["正确率"].map(lambda value: f"{value:.0%}"),
        hover_data={"作答次数": True, "正确率": ":.2%"},
        color="截面形状",
        title="各截面类型的正确率",
        labels={"截面形状": "截面形状", "正确率": "正确率"},
    )
    chart.update_layout(
        yaxis_range=[0, 1],
        yaxis_tickformat=".0%",
        height=310,
        margin=dict(l=10, r=10, t=50, b=0),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(chart, theme=None)

    st.markdown("##### 最近作答")
    recent = attempts.head(20).copy()
    recent["结果"] = recent["correct"].map({True: "✓", False: "✗"})
    recent = recent.rename(
        columns={
            "created_at": "时间",
            "actual_shape": "实际形状",
            "guess_sides": "你的判断（边数）",
            "actual_sides": "正确答案（边数）",
        }
    )
    st.dataframe(
        recent[["时间", "实际形状", "你的判断（边数）", "正确答案（边数）", "结果"]],
        hide_index=True,
    )
    st.caption("记录只保存在本机 data/progress.db；记录文件不会提交到公开仓库。")


_init_state()

st.title("🧊 空间截面 · 立体几何复习器")
st.markdown(
    "拖动正方体，调整切割平面，观察**截面**怎样在三角形、四边形、五边形和六边形之间变化。"
    "先猜一猜，再用 3D 模型验证。"
)

explore_tab, quiz_tab, records_tab = st.tabs(["探究截面", "猜一猜", "学习记录"])

with explore_tab:
    _render_explore()

with quiz_tab:
    _render_quiz()

with records_tab:
    _render_records()

with st.expander("关于这个小工具"):
    st.markdown(
        "几何计算由 Python + NumPy 完成，AI 只负责把已经算出的结果讲给学生听，"
        "不参与判断截面形状。配置 `LLM_API_KEY` 后使用 DeepSeek/OpenAI 兼容接口；"
        "没有配置时自动使用本地规则讲解。\n\n"
        "当前版本聚焦正方体截面。后续计划加入：导入书本章节生成知识框架、"
        "导入试卷生成错题集、按薄弱知识点生成强化练习。"
    )
