from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.llm_client import get_llm
from core.state import ResearchState

from tools.document_tools import (
    load_documents,
    search_evidence,
)


def generate_search_query(
    question: str,
    research_task: str,
    review_feedback: str,
) -> str:

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a research query specialist.

Generate a short keyword-based search query.

Rules:
- Return only the search query.
- Do not answer the research question.
- Do not invent evidence.
- Preserve the language of the research question.
- Use review feedback to improve the search.
"""
        ),
        (
            "human",
            """
Research question:
{question}

Research task:
{research_task}

Review feedback:
{review_feedback}
"""
        ),
    ])

    chain = (
        prompt
        | get_llm()
        | StrOutputParser()
    )

    query = chain.invoke({
        "question": question,
        "research_task": research_task,
        "review_feedback": review_feedback,
    })

    return query.strip()


def research_agent(state: ResearchState) -> dict:

    try:

        query = generate_search_query(
            question=state["question"],
            research_task=state["research_task"],
            review_feedback=state["review_feedback"],
        )

        if not query:
            query = state["question"]

        documents = load_documents("data")

        results = search_evidence(
            query=query,
            evidence=documents,
            top_k=5,
        )

        if not results:
            results = search_evidence(
                query=state["question"],
                evidence=documents,
                top_k=5,
            )

        merged_evidence = list(state["evidence"])

        for item in results:

            if item not in merged_evidence:
                merged_evidence.append(item)

        return {
            "evidence": merged_evidence,
            "error": None,
        }

    except Exception as exc:

        return {
            "error": f"Research Agent: {exc}",
        }