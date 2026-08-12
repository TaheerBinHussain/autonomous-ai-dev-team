# Framework Evaluation — DigitalSofts AI Agent Team

## Summary

All 5 frameworks were evaluated for building agent servers. Each was assigned to the agent group it fits best. This document records observations from the actual build.

---

## 1. OpenAI Agents SDK (CEO, CTO, Product Manager)

### Why assigned
The CEO→CTO/PM delegation pattern matches the SDK's "handoff" concept exactly. The SDK was designed around one agent handing off control to another, which mirrors an executive delegating to department heads.

### Provider Flexibility Check ✅

**Question:** Does OpenAI Agents SDK support non-OpenAI providers (Groq/Gemini)?

**Answer:** Yes, natively. Two paths:

**Path 1 — Direct Groq (chosen):**
```python
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel

groq_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY
)
model = OpenAIChatCompletionsModel(
    model="llama-3.3-70b-versatile",
    openai_client=groq_client
)
agent = Agent(name="CEO", model=model, instructions="...")
```

**Path 2 — LiteLLM (for Gemini fallback):**
```python
from agents.extensions.models.litellm_model import LitellmModel
agent = Agent(
    name="CEO",
    model=LitellmModel(model="gemini/gemini-1.5-flash"),
    instructions="..."
)
```

**Decision:** Path 1 (direct Groq) was used for all CEO/CTO/PM agents. Groq's API is OpenAI-compatible, so no proxy server is needed. Gemini is available as a one-line fallback via Path 2 if Groq is unavailable.

**Important config:** Set `OPENAI_AGENTS_DISABLE_TRACING=1` when not on OpenAI's platform. Otherwise, the SDK prints warnings about failing to export traces to OpenAI's servers.

### Observations
- **Good at:** Clean handoff pattern. `Runner.run()` is simple and returns `final_output` directly.
- **Awkward at:** JSON-structured output requires prompting discipline — the SDK doesn't enforce a schema by default (unlike Pydantic AI). We parse `final_output` as JSON manually.
- **Gotcha:** `Runner.run()` is async but the underlying handoff mechanism assumes you're using OpenAI's tracing. Disable tracing explicitly.

---

## 2. CrewAI (Engineer, Reviewer)

### Why assigned
The write→critique→revise loop is exactly what CrewAI's `Crew + Task + Agent` pattern is designed for. CrewAI thinks in terms of agents with roles, goals, backstories, and tasks — which maps cleanly to "write code" and "review code" as distinct task definitions.

### LLM Configuration
CrewAI uses LangChain under the hood. Groq is accessed via `ChatOpenAI` with a custom `base_url`:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
)
```

### Observations
- **Good at:** Role-based agent definitions feel natural. `backstory` makes the agent's behavior more consistent. `Crew.kickoff()` is simple.
- **Awkward at:** `kickoff()` is synchronous — wrap in `asyncio.get_event_loop().run_in_executor()` or use the newer async variant if available. In this build we run it directly (CrewAI ≥0.8 supports async execution).
- **Gotcha:** CrewAI can be verbose in logs. Set `verbose=False` in production.
- **Dependency concern:** CrewAI pulls in many dependencies (langchain, langchain-core, etc.). Pin carefully to avoid conflicts with langgraph.

---

## 3. Pydantic AI (QA, DevOps)

### Why assigned
Both QA and DevOps need to return *validated structured output*, not free-form text. Pydantic AI's `result_type=` parameter is exactly this — it validates and coerces the LLM's output into a Pydantic model, raising on invalid output rather than silently accepting garbage.

### LLM Configuration
```python
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

provider = OpenAIProvider(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
)
model = OpenAIModel("llama-3.3-70b-versatile", provider=provider)
agent = PydanticAgent(model=model, result_type=DeploymentPlan, ...)
```

### Observations
- **Good at:** `result_type=` eliminates manual JSON parsing entirely. If the LLM returns invalid JSON, Pydantic AI retries automatically. Excellent for DevOps and QA outputs.
- **Awkward at:** Streaming isn't as natural with structured output. Fine for this use case since we wait for the full response.
- **Gotcha:** Groq's `llama-3.3-70b-versatile` sometimes generates invalid JSON for complex nested schemas. Adding `system_prompt` guidance to "respond ONLY with valid JSON" significantly improves reliability.

---

## 4. Agno (Marketing, Research)

### Why assigned
Marketing and Research are simpler, more self-contained roles — they receive a question/brief and return an answer. Agno is lightweight and fast with minimal framework overhead, fitting these roles well. Its built-in knowledge retrieval also helps Research cache and reuse answers.

### LLM Configuration
```python
from agno.agent import Agent as AgnoAgent
from agno.models.openai import OpenAIChat

agent = AgnoAgent(
    model=OpenAIChat(
        id="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
        api_key=GROQ_API_KEY,
    ),
    name="ResearchAgent",
    instructions=["Be concise", "Return valid JSON"],
)
```

### Observations
- **Good at:** Minimal boilerplate. `agent.run(prompt)` returns immediately. Fast startup.
- **Awkward at:** Response is `agent.run(prompt).content` — less uniform than other frameworks' `result.final_output` / `result.data` patterns.
- **Gotcha:** Agno's `agent.run()` is synchronous in the base class — wrap in thread executor or use the async variant if calling from an async context.
- **Memory integration:** Agno has built-in storage backends, but we use our shared Chroma vector store for consistency across all 9 agents.

---

## 5. LangGraph (Orchestrator)

### Why assigned
LangGraph owns the overall pipeline state and routing decisions. This is precisely what it's designed for — a typed state that passes through deterministic nodes, with edges that are code (not LLM decisions). Using LangGraph for routing ensures agents decide *content*, never *flow*.

### Observations
- **Good at:** Type-safe state (TypedDict), parallel node execution with `asyncio.gather`, clear graph compilation and visualization.
- **Awkward at:** Debugging infinite loops during development. Add `recursion_limit` in `ainvoke` config if needed.
- **Gotcha:** LangGraph's `END` node must be imported from `langgraph.graph`, not `langgraph.constants`. Import path changed between versions.

---

## Cross-Framework Compatibility Verdict

All 5 frameworks interoperate perfectly via A2A:
- Each agent's HTTP A2A server (FastAPI-based) is framework-agnostic
- The A2A client sends plain JSON over HTTP — the receiving agent doesn't know or care what framework produced the request
- `test_cross_framework_a2a.py` proves this: a CrewAI Engineer successfully calls an Agno Research agent and receives a structured response

The framework-per-agent design works exactly as intended.

---

## Framework Dependency Matrix

| Framework | Python Requirement | Key Dependencies | Groq Access |
|---|---|---|---|
| OpenAI Agents SDK | ≥3.10 | `openai`, `agents` | via `AsyncOpenAI(base_url=...)` |
| CrewAI | ≥3.10 | `crewai`, `langchain-openai` | via `ChatOpenAI(base_url=...)` |
| Pydantic AI | ≥3.9 | `pydantic-ai`, `openai` | via `OpenAIProvider(base_url=...)` |
| Agno | ≥3.10 | `agno` | via `OpenAIChat(base_url=...)` |
| LangGraph | ≥3.9 | `langgraph`, `langchain-core` | N/A (pure orchestration) |

All frameworks support Python 3.12 (our Dockerfile base). No incompatibilities detected.
