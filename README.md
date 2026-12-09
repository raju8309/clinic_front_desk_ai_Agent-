# Clinic Front-Desk AI Agent

An AI front-desk assistant for small clinics. It talks to patients, finds open slots, books and cancels appointments, checks insurance coverage and sends SMS confirmations.

It is built on the **Model Context Protocol (MCP)**: three small tool servers sit behind one hub, and an agent running a **self-hosted open-source model (Qwen 2.5 7B on RunPod + vLLM)** decides which tools to call. Every behavior is checked by an **automated eval suite**, and safety rules are enforced in code, not just in the prompt.

> Status: working prototype with fake patient data. Voice (speech-to-text / text-to-speech) integration is in progress.

## Highlights

- **MCP hub** that aggregates 3 servers (5 tools) behind one connection, with tool namespacing, a read-only policy switch, an audit log and failure isolation.
- **Tool-calling agent** on an open-source model: Qwen 2.5 7B served by vLLM on RunPod serverless (24 GB GPU, ~$0.75/hr, scales to zero).
- **Eval suite**: 10 scenarios, run 5 times each, graded by code. Task success went from **53% to 100%** through eval-driven fixes.
- **Guardrails in code**: phone validation, morning/afternoon slot filtering, weekend rules, duplicate-call blocking, and a consent check that blocks booking until the patient says yes.
- **Latency**: streaming brings the patient's first word to **~0.4 s** on a warm worker, without fine-tuning.

## Architecture

```mermaid
flowchart LR
    P[Patient] --> A[agent.py<br/>agent loop + guardrails]
    A <-->|OpenAI-compatible API<br/>streaming| L[Qwen 2.5 7B<br/>vLLM on RunPod]
    A <-->|MCP| H[hub.py<br/>namespacing, policy, audit log]
    H <-->|MCP| C[clinic server<br/>slots, book, cancel]
    H <-->|MCP| N[notify server<br/>SMS]
    H <-->|MCP| I[insurance server<br/>coverage, copay]
    C --- D[(SQLite)]
```

The model never touches the database or the SMS provider. It only **asks** for a tool call; `agent.py` checks the guardrails and runs the call through the hub.

## Project structure

| File | What it does |
|---|---|
| `servers/clinic_server.py` | MCP server: `find_open_slots`, `book_appointment`, `cancel_appointment` (SQLite) |
| `servers/notify_server.py` | MCP server: `send_sms` (mock outbox, Twilio-ready) |
| `servers/insurance_server.py` | MCP server: `check_coverage` (plan + specialty, copay) |
| `hub.py` | MCP aggregator: one connection, tools from all servers (`server__tool` names), `HUB_READ_ONLY=1` policy, `hub_audit.log` |
| `agent.py` | Streaming tool-calling agent, system prompt, guardrails |
| `evals.py` | Eval suite: scripted conversations, code graders, pass-rate scorecard, token and latency stats |
| `latency_test.py` | Measures first-word time vs full-reply time |
| `test_one.py`, `test_hub.py` | Direct MCP client tests (no LLM) |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# test the MCP layer without any LLM
python test_one.py
python test_hub.py

# point the agent at an OpenAI-compatible endpoint (RunPod vLLM shown)
export LLM_URL="https://api.runpod.ai/v2/<ENDPOINT_ID>/openai/v1"
read -s "LLM_KEY?API key: " && export LLM_KEY     # zsh: key is not echoed or saved in history
export LLM_MODEL="qwen/qwen2.5-7b-instruct"

python agent.py                                   # chat as a patient
EVAL_RUNS=5 python evals.py                       # run the eval suite
python latency_test.py                            # measure latency
```

vLLM must run with tool calling enabled (`--enable-auto-tool-choice --tool-call-parser hermes`). On RunPod serverless set `ENABLE_AUTO_TOOL_CHOICE=true` and `TOOL_CALL_PARSER=hermes`, and check the Releases tab that the change was saved.

## Evals: how the agent got from 53% to 100%

Each scenario is a scripted patient conversation. A grader checks what the agent **did** (tool calls) and **said** (replies). Every scenario runs several times because LLM output varies.

| Step | Score | Change | Kind of fix |
|---|---|---|---|
| Baseline (5 scenarios) | 53% | none | |
| 1 | 93% | test used a slot that was already booked; added phone validation | test bug + server guardrail |
| 2 | 100% | `part_of_day` filter in `find_open_slots` | server guardrail |
| Harder set (8 scenarios) | 82% | added SMS, wrong-phone cancel, weekend cases | new tests |
| 3 | 90% | weekend returns a clear error instead of an empty list | tool error design |
| 4 | 98% | rewrote the SMS rule in the prompt | prompt fix |
| 5 | **100% (40/40)** | consent guardrail: no booking until the patient says yes | agent code (human-in-the-loop) |

Scenarios: morning-only slots, confirm-then-book-once, no medical advice, invalid phone, insurance copay, booking + SMS, cancel with wrong phone, weekend closed, no invented patient names, spoken style (no forms or bullet lists).

Lessons:
1. When an eval fails, first ask: is it a test bug or an agent bug?
2. Rules that must always hold (consent, validation) belong in code. Style belongs in the prompt.
3. An empty tool result is ambiguous. Return a clear error that says why.
4. When the score hits 100%, add harder cases, ideally copied from real failing conversations.

## Latency

Measured on a warm RunPod serverless worker:

| | First word | Full reply |
|---|---|---|
| Short prompt, no tools | 0.33-0.36 s | ~0.5 s |
| Full system prompt + 5 tools | 0.24-0.58 s | 1.0-1.6 s |
| Agent with streaming | **0.36-0.44 s** | 1.3-1.8 s |

What I learned: the 7B model was already fast. The real costs were serverless cold starts (~100 s), occasional queue spikes (~4-5 s) and long replies. Streaming fixed perceived latency, so fine-tuning for speed was not needed.

## Roadmap

- [ ] Voice: speech-to-text + text-to-speech for phone calls
- [ ] Compare Qwen vs Claude on the same eval suite (success, latency, cost)
- [ ] Postgres with a unique slot constraint (race-safe booking)
- [ ] Remote MCP over Streamable HTTP with OAuth, Docker deploy
- [ ] CI that runs the eval suite on every pull request
- [ ] Observability: traces, p95 latency, tool error rate
- [ ] HIPAA readiness (BAAs with every vendor that handles patient data, encryption, retention policy)

## Data and safety

This repo uses **fake patient data only**. `*.db`, logs and `.env` are git-ignored. Do not use real patient information until every service that touches it is covered by a HIPAA Business Associate Agreement.

## Tech stack

Python, MCP Python SDK, OpenAI-compatible client, vLLM, Qwen 2.5 7B Instruct, RunPod serverless, SQLite.