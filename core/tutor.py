"""Optional LLM explanation layer with a deterministic local fallback.

The geometry result is always computed by :mod:`core.geometry`.  The LLM is
only asked to explain facts that the program already knows; it never decides
the shape of the section.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .geometry import Section

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Explanation:
    text: str
    source: str  # "ai" or "local"
    error: str | None = None


def llm_available() -> bool:
    """Whether an API key is configured for the optional AI explanation."""

    return bool(os.getenv("LLM_API_KEY", "").strip())


def local_explanation(section: Section) -> str:
    """A deterministic explanation that works without any API key."""

    if section.sides == 0:
        return "当前平面没有与正方体相交，所以不存在截面。把平面位置 t 调回 0 附近再试试。"
    if section.sides == 1:
        return "当前平面只在一点处碰到正方体，截面退化成了一个点。把平面位置调回 0 附近再试试。"
    if section.sides == 2:
        return "当前平面只与正方体交出一条线段，还没有形成多边形截面。稍微调整平面的方向或位置。"
    if section.shape_name == "退化截面":
        return "当前截面退化了。调整平面方向或位置后再观察。"

    opening = f"这个截面有 {section.sides} 条边，是{section.shape_name}。"
    if section.shape_name in {"正六边形", "正方形", "等边三角形"}:
        opening = f"这个截面有 {section.sides} 条边，是一个{section.shape_name}。"

    return (
        opening
        + "旋转正方体，观察截面的每一条边分别落在正方体的哪个面上；"
        + "再移动平面，看看边数什么时候会增加或减少。"
    )


def _build_prompt(section: Section) -> tuple[str, str]:
    normal = ", ".join(f"{value:.4f}" for value in section.normal)
    vertices = "; ".join(
        "(" + ", ".join(f"{value:.2f}" for value in point) + ")"
        for point in section.points[:8]
    )
    facts = (
        "正方体中心在原点，棱长为 2。\n"
        f"平面单位法向量 n = ({normal})，平面方程 n·x = {section.offset:.4f}，"
        f"相对位置 t = {section.t:.4f}。\n"
        f"程序计算结果：截面边数 = {section.sides}，形状 = {section.shape_name}，"
        f"面积 = {section.area:.4f}。\n"
        f"截面顶点坐标：{vertices if vertices else '无'}。\n"
    )
    system = (
        "你是一名耐心的高中立体几何老师。请只使用给出的计算结果，不要改变或重新计算结论。"
        "用 2 到 4 句简洁中文，先说明截面的边数和形状，再帮助学生把这些边与正方体的表面联系起来，"
        "最后给一个观察或动手建议。注意：平面经过顶点或棱时，截面的边数不一定等于平面穿过的面数，"
        "不要做这种未经计算的断言。只输出纯文本，不要使用 Markdown 标题或列表。"
    )
    return system, facts


def explain_section(section: Section) -> Explanation:
    """Ask the configured LLM for an explanation, falling back to local text."""

    fallback = local_explanation(section)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return Explanation(fallback, "local")

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            timeout=25.0,
        )
        system, facts = _build_prompt(section)
        response = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": facts},
            ],
            temperature=0.2,
            max_tokens=260,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            return Explanation(fallback, "local", "AI 返回了空内容，已使用本地讲解。")
        return Explanation(text, "ai")
    except Exception:
        return Explanation(
            fallback,
            "local",
            "AI 讲解暂时不可用，已使用本地讲解。请检查 API Key、网络或模型额度。",
        )
