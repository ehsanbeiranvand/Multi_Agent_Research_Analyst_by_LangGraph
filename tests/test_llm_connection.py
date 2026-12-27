from core.llm_client import get_llm


def test_llm_connection():
    llm = get_llm()

    response = llm.invoke(
        "What is artificial intelligence? "
        "Answer in one short sentence."
    )

    print("\nModel response:", response.content)

    assert isinstance(response.content, str)
    assert response.content.strip()