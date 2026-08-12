# DigitalSofts AI Agent Team — Architecture

## Overview

This system is a 9-agent AI "software company" that processes a natural language feature request and produces:
requirements, a technical plan, working code, test results, a deployment plan, and marketing copy — all from a single `POST /projects/run`.

---

## Pipeline Flow

```
                    ┌─────────────────────────────────────────────────┐
                    │              LangGraph StateGraph                │
                    │                 (Routing Logic)                  │
                    └─────────────────────────────────────────────────┘
                                          │
                                    [GRAPH hop]
                                          │
                              ┌───────────▼───────────┐
                              │    CEO Agent (9001)    │
                              │  [OpenAI Agents SDK]   │
                              └───────────┬───────────┘
                                          │ parallel
                           ┌──────────────┴──────────────┐
                           │                             │
                    [GRAPH hop]                   [GRAPH hop]
                           │                             │
              ┌────────────▼──────────┐    ┌────────────▼──────────┐
              │  CTO Agent (9002)     │    │  PM Agent (9003)      │
              │  [OpenAI Agents SDK]  │    │  [OpenAI Agents SDK]  │
              │  → TechPlan           │    │  → Requirements        │
              └───────────────────────┘    └───────────────────────┘
                           │                             │
                           └──────────────┬──────────────┘
                                          │
                                    [GRAPH hop]
                                          │
                         ┌────────────────▼────────────────┐
                         │     Engineer Agent (9004)        │
                         │     [CrewAI]                     │
                         │     → CodeArtifact               │
                         └────────────────┬────────────────┘
                                          │
                              ┌───────────▼───────────┐
                              │  Reviewer Agent (9005) │  ← GRAPH or
                              │  [CrewAI]              │    negotiation
                              │  → ReviewResult        │    (max 3 rounds)
                              └───────────┬───────────┘
                              (loop ≤3) ──┘ if rejected
                                          │ if approved
                                    [GRAPH hop]
                                          │
                         ┌────────────────▼────────────────┐
                         │      QA Agent (9007)             │
                         │      [Pydantic AI]               │
                         │      → TestResult                │
                         └────────────────┬────────────────┘
                              ┌───────────▼───────────┐
                              │  Engineer (on failure) │
                              │  fix + re-test         │
                              └───────────────────────┘
                              (loop ≤3) ──┘ if failing
                                          │ if passing
                                    [GRAPH hop]
                                          │
                         ┌────────────────▼────────────────┐
                         │     DevOps Agent (9006)          │
                         │     [Pydantic AI]                │
                         │     → DeploymentPlan             │
                         └────────────────┬────────────────┘
                                          │ parallel
                           ┌──────────────┴──────────────┐
                           │                             │
                    [GRAPH hop]                   [GRAPH hop]
                           │                             │
              ┌────────────▼──────────┐    ┌────────────▼──────────┐
              │  Marketing (9008)     │    │  Research (9009)      │
              │  [Agno]               │    │  [Agno]               │
              │  → MarketingCopy      │    │  → ResearchAnswer     │
              └───────────────────────┘    └───────────────────────┘
                           │                             │
                           └──────────────┬──────────────┘
                                    [GRAPH hop]
                                          │
                              ┌───────────▼───────────┐
                              │  CEO Agent (compile)   │
                              │  → ProjectRunResult    │
                              └───────────────────────┘
```

---

## Graph-Driven vs. Direct A2A Hops

Two types of agent communication are tracked separately in `TraceStore`:

| Type | `hop_type` | Who initiates | Example |
|---|---|---|---|
| **Graph** | `"graph"` | LangGraph orchestrator | Orchestrator → Engineer for code generation |
| **Direct A2A** | `"direct_a2a"` | Agent itself (ad-hoc) | Engineer → Research for library lookup |

**Key rule:** LangGraph owns *routing decisions*. Agents decide *content*, never flow.

Direct A2A hops are logged separately in `TraceStore` and appear in `ProjectRunResult.trace` with `hop_type="direct_a2a"` — they are always visible and never hidden in text logs.

**Example direct A2A hops:**
- `CTO → Research`: "What are best practices for this tech stack?"
- `Engineer → Research`: "What library should I use for async HTTP?"

---

## Framework-per-Agent Design

| Agent(s) | Port(s) | Framework | Why This Pairing |
|---|---|---|---|
| CEO, CTO, Product Manager | 9001–9003 | **OpenAI Agents SDK** | Handoff pattern matches CEO delegating to CTO/PM; supports Groq via custom `base_url` |
| Engineer, Reviewer | 9004–9005 | **CrewAI** | Iterative write→critique→revise loop; CrewAI's `Crew + Task` pattern fits negotiation |
| QA, DevOps | 9006–9007 | **Pydantic AI** | Their outputs are typed data (`TestResult`, `DeploymentPlan`); Pydantic AI's `result_type=` ensures validated output |
| Marketing, Research | 9008–9009 | **Agno** | Lightweight, fast, built-in knowledge retrieval; fits self-contained one-shot roles |
| Top-level flow | — | **LangGraph** | State graph owns overall pipeline routing; routing is code, not LLM decisions |

**Framework isolation rule:** Each framework is an internal implementation detail of that agent's server. No framework's internals are imported into another agent's file. Only A2A messages cross the boundary.

---

## Memory System

All 9 agents share a Chroma vector store, scoped per `project_id`:

```
Write: Agent completes task → embed output text → upsert into Chroma collection
Read:  Agent starts task → embed query → query Chroma → receive top-k relevant context
```

The collection name is derived from `project_id`, so context accumulates *across runs* within the same project.

### Memory Persistence Tradeoff (Zero-Cost)

Render's free-tier disk is ephemeral — it resets on redeploys. The solution:

1. **After each run:** export Chroma collection → commit to `memory-snapshots/{run_id}.json` in the GitHub repo via the existing GitHub MCP server + PAT.
2. **On cold start:** pull latest snapshots from GitHub → reload into fresh local Chroma before serving traffic.

**Known limitation:** A crash mid-run loses that run's memory additions (snapshot commits at run *completion*). A paid Render disk eliminates this — set `CHROMA_PERSIST_DIR` and the code switches automatically.

---

## Reflection System

Every agent performs one self-critique pass on its draft output before returning it:

```
Agent produces draft → reflect_on_output() → LLM critiques draft → revised output
```

Hard-capped at 1 extra round per agent per task (Rule 10). Never reflects on a reflection (`_depth` guard enforces this).

---

## Negotiation Loops

Two capped negotiation loops exist:

| Loop | Participants | Max Rounds | On Cap |
|---|---|---|---|
| Code review | Engineer ↔ Reviewer | 3 | Mark capped=True, continue with best available code |
| Test fixing | Engineer ↔ QA | 3 | Mark capped=True, continue with failure flag |

---

## Runtime Supervision [v5]

Each agent's asyncio task is wrapped in `supervisor.py`:
- Catches unhandled exceptions during a run
- Restarts with exponential backoff (2^n seconds, max 60s)
- Cap: 3 restarts per agent per 5-minute rolling window → then marks agent `"down"`
- `GET /health/agents` exposes per-agent status + restart counts
- Orchestrator checks `is_agent_up(name)` before routing to any agent (Rule 18)

---

## Trace Aggregation [v5]

`TraceStore` (in-memory, asyncio.Lock-protected):
- Every A2A hop is written at the moment it happens — not reconstructed after the fact
- Keyed by `run_id` → ordered list of `TraceEvent`
- `ProjectRunResult.trace` is populated from `TraceStore.get_trace(run_id)` — it's the real thing

---

## MCP Tools

Two MCP servers run as asyncio tasks inside the container:

| Server | Tools | Scope |
|---|---|---|
| `filesystem_server.py` | `read_file`, `write_file`, `list_directory`, `delete_file` | Scoped to `workspace/` dir, path traversal rejected |
| `github_server.py` | `get_file`, `create_or_update_file`, `list_directory` | GitHub API via PAT; also used by `persistence.py` for snapshots |

---

## Security Model

- All 9 A2A servers bind to `127.0.0.1` only — never exposed outside the container
- MCP servers are also loopback-only
- No auth on internal servers — the `127.0.0.1` boundary is the security perimeter
- All secrets in env vars only — no hardcoded keys anywhere
- `gitleaks` CI scan enforces this in every PR/push
- Filesystem MCP rejects path traversal attempts (raises before any disk access)
- QA agent never `eval()` or `exec()` LLM output — `subprocess` only with a 30s timeout
