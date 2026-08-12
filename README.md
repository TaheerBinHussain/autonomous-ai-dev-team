# DigitalSofts AI Employee Agent Team

A production-ready 9-agent AI team that communicates over the [A2A protocol](https://a2aproject.github.io/), orchestrated by LangGraph, and deployed as a **single Docker container** on Render's free tier. The entire stack is **zero-cost**.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  Docker Container (one process)                                  │
│                                                                  │
│  FastAPI :8000                                                   │
│  ├── POST /projects/run  ──► LangGraph Orchestrator             │
│  ├── GET  /health                                               │
│  └── GET  /health/agents  ──► Supervisor status                 │
│                                                                  │
│  LangGraph State Graph (orchestrator_graph.py)                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ CEO → [CTO ‖ PM] → Engineer ⇄ Reviewer → QA ⇄ Engineer    │ │
│  │     → DevOps → [Marketing ‖ Research] → CEO/Reporter      │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  A2A Servers (all on 127.0.0.1, ports 9001–9009)               │
│  ┌──────────┐ ┌──────┐ ┌────┐ ┌──────────┐ ┌────────┐        │
│  │ CEO:9001 │ │CTO   │ │ PM │ │Engineer  │ │Reviewer│        │
│  │(OAI SDK) │ │:9002 │ │9003│ │:9004     │ │:9005   │        │
│  │          │ │(OAI) │ │OAI │ │(CrewAI)  │ │(Crew)  │        │
│  └──────────┘ └──────┘ └────┘ └──────────┘ └────────┘        │
│  ┌──────────┐ ┌──────┐ ┌──────────┐ ┌──────────┐             │
│  │DevOps    │ │QA    │ │Marketing │ │Research  │             │
│  │:9006     │ │:9007 │ │:9008     │ │:9009     │             │
│  │(PydanAI) │ │(Pyd) │ │(Agno)    │ │(Agno)    │             │
│  └──────────┘ └──────┘ └──────────┘ └──────────┘             │
│                                                                  │
│  MCP Servers (internal)                                          │
│  ├── filesystem_server (workspace/ scoped)                      │
│  └── github_server (GitHub API via PAT)                         │
│                                                                  │
│  Memory: Chroma (embedded, file-based)                          │
│  Trace: In-process TraceStore (per run_id)                      │
│  Supervisor: Asyncio task watcher + restart                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Framework-per-Agent Design

Each agent group uses the framework best suited to its job. All agents still communicate via the same A2A protocol — the framework choice is an internal implementation detail.

| Agent(s) | Port(s) | Framework | Rationale |
|---|---|---|---|
| CEO, CTO, Product Manager | 9001–9003 | **OpenAI Agents SDK** | Handoff pattern matches CEO delegating to CTO/PM |
| Engineer, Reviewer | 9004–9005 | **CrewAI** | Iterative write→critique→revise loop |
| QA, DevOps | 9006–9007 | **Pydantic AI** | Structured validated output (TestResult, DeploymentPlan) |
| Marketing, Research | 9008–9009 | **Agno** | Lightweight, fast, built-in memory/knowledge retrieval |
| Top-level flow | — | **LangGraph** | State graph owns overall pipeline routing |

**Key design rule:** LangGraph owns *routing decisions*. Agents decide *content*, never flow.

---

## Graph-Driven vs. Direct A2A Calls

Two types of agent communication exist and are tracked separately in the trace:

- **`graph`** — LangGraph orchestrates the call. Scripted. Always visible in the state graph.
- **`direct_a2a`** — Any agent calling any other agent mid-task (e.g., Engineer→Research for a factual lookup). Logged in TraceStore separately so it's always visible which were ad-hoc.

---

## Memory Persistence (Zero-Cost Tradeoff)

Render's free-tier disk is ephemeral and resets on redeploys. Rather than paying for a persistent disk, this project uses a **GitHub-snapshot strategy**:

1. After each run, the Chroma collection is exported to JSON and committed to `memory-snapshots/{run_id}.json` in the project repo via the existing GitHub MCP server.
2. On cold start, the app pulls the latest snapshots and reloads them into a fresh local Chroma file before serving traffic.

**Known limitation:** A crash mid-run loses that run's memory (snapshot is committed at run completion). A paid Render disk eliminates this — set `CHROMA_PERSIST_DIR` env var and the code switches automatically.

---

## Local Setup

### Prerequisites
- Python 3.12+
- API keys (all free tiers):
  - [Groq](https://console.groq.com) — `GROQ_API_KEY`
  - [Gemini](https://aistudio.google.com) — `GEMINI_API_KEY`
  - [Jina AI](https://jina.ai) — `EMBEDDING_API_KEY`
  - GitHub PAT with `repo` scope — `GITHUB_PAT`

### Quick Start

```bash
git clone https://github.com/your-username/digitalSofts-ai-team.git
cd digitalSofts-ai-team

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your real API keys

# Run
uvicorn app.main:app --reload

# Open UI
open http://localhost:8000/static/index.html
```

### Run Tests

```bash
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/test_orchestrator_full_run.py -v
```

### Docker

```bash
docker build -t digitalSofts-ai .
docker run -p 8000:8000 --env-file .env digitalSofts-ai
```

---

## Deployment (Render Free Tier)

1. Push repo to GitHub
2. Create a new **Web Service** on Render, connect repo
3. Set all environment variables from `.env.example` in Render's dashboard
4. Render auto-detects `Dockerfile` and deploys
5. Free tier gives ~512MB RAM — adequate for 9 lightweight asyncio agent processes

---

## Known Limitations

| Limitation | Impact | Resolution |
|---|---|---|
| Render ephemeral disk | Memory lost on redeploy → GitHub snapshot restores it on next cold start | Pay for Render disk + set `CHROMA_PERSIST_DIR` |
| Groq free-tier rate limits | 429 errors under sustained load | Retry decorator handles transient; upgrade to paid Groq for production |
| Jina free tier is non-commercial (CC-BY-NC) | Fine for development/prototyping | Switch to paid Jina or another embedding API in prod |
| Single container, 512MB RAM | All 9 agents always-on may get tight under peak load | Set `LAZY_AGENTS=1` env var (stub in config) to spin agents on-demand |

---

## File Structure

```
digitalSofts-ai-team/
├── app/
│   ├── main.py                    # FastAPI app, lifespan, /health, /health/agents
│   ├── entrypoint.py              # Starts all 9 A2A servers + MCP servers
│   ├── core/
│   │   ├── config.py              # pydantic-settings, all env vars
│   │   ├── logging.py             # Structured JSON logs (structlog)
│   │   ├── retry.py               # tenacity decorator
│   │   ├── persistence.py         # Chroma ↔ GitHub snapshot
│   │   └── supervisor.py          # Agent task supervision + restart
│   ├── middleware/
│   │   └── rate_limit.py          # In-memory sliding-window rate limiter
│   ├── models/
│   │   └── agent_schemas.py       # All Pydantic models incl. TraceEvent, AgentStatus
│   ├── agents/
│   │   ├── tracing.py             # TraceStore — per-run event log
│   │   ├── a2a_client.py          # A2A send wrapper + TraceStore integration
│   │   ├── reflection.py          # One-round self-critique helper
│   │   ├── orchestrator_graph.py  # LangGraph StateGraph
│   │   ├── memory/
│   │   │   ├── embeddings.py      # Jina AI API wrapper
│   │   │   └── vector_store.py    # Chroma client, scoped per run_id
│   │   └── a2a_servers/
│   │       ├── ceo_server.py      # port 9001, OpenAI Agents SDK
│   │       ├── cto_server.py      # port 9002, OpenAI Agents SDK
│   │       ├── product_manager_server.py  # port 9003, OpenAI Agents SDK
│   │       ├── engineer_server.py # port 9004, CrewAI
│   │       ├── reviewer_server.py # port 9005, CrewAI
│   │       ├── devops_server.py   # port 9006, Pydantic AI
│   │       ├── qa_server.py       # port 9007, Pydantic AI
│   │       ├── marketing_server.py # port 9008, Agno
│   │       └── research_server.py # port 9009, Agno
│   ├── mcp_servers/
│   │   ├── filesystem_server.py   # MCP: scoped file read/write
│   │   └── github_server.py       # MCP: GitHub API via PAT
│   └── api/
│       └── routes_agents.py       # POST /projects/run
├── tests/
│   ├── conftest.py
│   ├── unit/                      # One per agent + supervisor
│   ├── integration/               # A2A loops, MCP, memory, cross-framework
│   └── test_orchestrator_full_run.py
├── docs/
│   ├── architecture.md
│   ├── framework-evaluation.md
│   └── agent-cards/               # 9 Agent Card JSON files
├── .github/workflows/ci.yml
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```
