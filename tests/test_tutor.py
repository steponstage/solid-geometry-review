from core.geometry import section_from_angles
from core.presets import PRESETS_BY_ID
from core.tutor import explain_section, llm_available, local_explanation


def test_local_fallback_without_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    preset = PRESETS_BY_ID["hexagon_mid"]
    section = section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)

    assert llm_available() is False
    explanation = explain_section(section)
    assert explanation.source == "local"
    assert "正六边形" in explanation.text
    assert explanation.error is None


def test_local_explanation_handles_degenerate_sections():
    preset = PRESETS_BY_ID["triangle_vertices"]
    section = section_from_angles(preset.theta_deg, preset.phi_deg, 1.0)
    assert section.sides < 3
    assert "一点" in local_explanation(section)


def test_llm_available_reads_env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    assert llm_available() is True
