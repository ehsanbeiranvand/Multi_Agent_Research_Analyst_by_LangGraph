from core.state import create_initial_state
from agents.research_agent import research_agent


def test_research_integration(tmp_path, monkeypatch):

    data_path = tmp_path / "data"
    data_path.mkdir()

    source_text = (
        "Local LLMs improve data privacy because "
        "sensitive information remains on local systems."
    )

    (data_path / "privacy.txt").write_text(
        source_text,
        encoding="utf-8",
    )

    (data_path / "robotics.txt").write_text(
        "Robotics involves motors and sensors.",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    state = create_initial_state(
        "How do local LLMs improve data privacy?"
    )

    state["research_task"] = (
        "Find evidence about local LLM privacy."
    )

    result = research_agent(state)

    print("\nResearch Agent Result:")

    for item in result.get("evidence", []):
        print("\nSource:", item["source"])
        print("Page:", item["page"])
        print("Content:", item["content"])

    print("\nError:", result["error"])

    assert result["error"] is None

    assert any(
        item["source"] == "privacy.txt"
        and item["content"] == source_text
        for item in result["evidence"]
    )