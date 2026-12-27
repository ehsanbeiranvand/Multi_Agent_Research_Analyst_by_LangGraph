
# Multi-Agent Research Analyst by LangGraph

A locally powered multi-agent research and document analysis system built with Python, LangChain, LangGraph, and Ollama.

The system coordinates four specialized agents to retrieve evidence from documents, generate grounded research reports, independently review results, and manage adaptive research workflows.

## Project Overview

This project demonstrates practical Multi-Agent Engineering using a custom agent architecture orchestrated by LangGraph.

The entire system runs locally without paid LLM APIs, cloud services, or GPU requirements.

## Architecture

```mermaid
flowchart TD
    A[User Question] --> S[Supervisor Agent]
    S -->|Research| R[Research Agent]
    R --> S
    S -->|Analysis| N[Analyst Agent]
    N --> S
    S -->|Review| V[Reviewer Agent]
    V --> S
    S -->|Approved| F[Final Report]
    S -->|Limits or Error| X[Safe Termination]
    F --> M[Markdown Report]
    D[(PDF and TXT Documents)] --> R
    D --> V
```

## Agent Responsibilities

| Agent | Responsibility |
|---|---|
| Supervisor | Workflow orchestration, routing, retry management |
| Research | Document processing and evidence retrieval |
| Analyst | Evidence-grounded research report generation |
| Reviewer | Source verification, citation validation and report evaluation |

## Key Features

- Custom four-agent architecture
- LangGraph state-based orchestration
- Conditional agent routing
- Shared workflow state
- Adaptive research and revision loops
- Local LLM inference
- PDF and TXT document processing
- Keyword-based evidence retrieval
- Evidence-grounded report generation
- Independent reviewer responsibilities
- Source and citation validation
- Hybrid deterministic and semantic verification
- Adaptive atomic verification
- Evaluation caching
- Bounded execution and retry management
- Persian and English language support
- Interactive command-line interface
- Automatic Markdown report export

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10 | Core application development |
| LangChain | LLM interaction and prompt management |
| LangGraph | Multi-agent workflow orchestration |
| Ollama | Local LLM inference |
| Qwen2.5:3B | Language model |
| PyMuPDF | PDF document processing |
| Pydantic | Structured output validation |
| Pytest | Software testing |
| Markdown | Research report export |

## Project Structure

```text
Multi_Agent_Research_Analyst_by_LangGraph/
│
├── agents/
│   ├── supervisor_agent.py
│   ├── research_agent.py
│   ├── analyst_agent.py
│   └── reviewer_agent.py
│
├── config/
│   └── settings.py
│
├── core/
│   ├── llm_client.py
│   ├── state.py
│   └── atomic_verification.py
│
├── tools/
│   └── document_tools.py
│
├── workflows/
│   └── research_graph.py
│
├── data/
├── reports/
├── tests/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Create a virtual environment

```powershell
py -3.10 -m venv venv
```

### 2. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure the local language model

Install Ollama and ensure the following model is available:

```text
qwen2.5:3b
```

Check installed models:

```powershell
ollama list
```

If the model is not already installed:

```powershell
ollama pull qwen2.5:3b
```

Default Ollama endpoint:

```text
http://localhost:11434
```

## Usage

Place PDF or TXT documents directly inside the `data` directory.

Run the application from the project root:

```powershell
python main.py
```

Enter a research question when prompted.

Example:

```text
What are the benefits and limitations of local LLMs?
```

The application automatically:

1. Retrieves relevant evidence.
2. Generates a research report.
3. Reviews the report and its sources.
4. Requests additional research or revision when necessary.
5. Displays an approved final report.
6. Saves the approved report to the reports directory.

Enter `exit` to close the application.

## Example Execution

```text
Research Attempts: 1
Review Iterations: 1
Evidence Count: 3
Review Status: approved
Next Agent: finish
Error: None
```

## Report Output

Approved research reports are saved as UTF-8 Markdown files.

```text
reports/
└── research_report_YYYYMMDD_HHMMSS_ID.md
```

Each report includes:

- Research question
- Final research report
- Evidence citations
- Source filenames
- PDF page numbers
- Execution metadata

## Engineering Concepts

This project demonstrates:

- Multi-Agent System Design
- Agent Orchestration
- Supervisor Architecture
- State Management
- Conditional Routing
- Agent Collaboration
- Tool Engineering
- Retrieval-Augmented Generation
- Context Engineering
- Structured Output
- Adaptive Verification
- Error Handling
- Local AI Deployment

## Validation

The project includes unit tests, integration tests, and end-to-end workflow tests.

Successfully demonstrated scenarios include:

- Agent routing
- Document retrieval
- Source verification
- Citation validation
- Adaptive verification
- English document analysis
- Persian document analysis
- Multi-document research
- PDF end-to-end execution
- Interactive application execution
- Automatic report generation

## Current Limitations

- Retrieval is based on keyword matching.
- No vector database is currently integrated.
- Documents are processed during research execution.
- Scanned PDFs require additional OCR support.
- Atomic fallback supports a limited set of question patterns.
- Semantic verification remains dependent on LLM reliability.
- The current interface is command-line based.
- Large-scale production deployment has not been validated.

## Future Development

- Agentic RAG
- Vector database integration
- Semantic and hybrid retrieval
- Document chunking and indexing
- API-based deployment
- Web-based user interface
- Document upload management

## Project Purpose

This project was developed as a practical AI Agent Engineering portfolio project focused on custom multi-agent architecture, LangGraph orchestration, local language models, and evidence-grounded research automation.

## Author

**Ehsan Beiranvand**

AI Developer | LLM | RAG | Multi-Agent Engineering

GitHub: https://github.com/ehsanbeiranvand
