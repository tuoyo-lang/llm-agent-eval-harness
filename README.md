# LLM Agent Evaluation Harness

A modular Python evaluation framework for testing tool-calling AI agents against regression edge cases, non-deterministic flakiness ($pass^k$ consistency), and qualitative rubric standards using **Google Gemini** and **Pydantic**.

## Why This Exists
Standard software unit tests fail on LLM agents because model outputs vary across identical runs. Conversely, manually eyeballing demo outputs misses silent production failures—such as skipped database lookups, unauthorized tool calls, or tone regressions after a prompt edit.

This harness combines **deterministic telemetry assertions** with **schema-enforced LLM-as-a-Judge grading** in a single reusable pipeline.

## Core Evaluation Capabilities
1. **Deterministic Verdict & Value Assertions:** Verifies required decision tags (`[ESCALATED]`, `[HEALTHY]`, `[NOT_FOUND]`) and exact deterministic figures (e.g., `2.7` days of stock cover).
2. **Tool-Call Compliance & Guardrails:** Enforces both `required_tools` (confirming live tool queries) and `forbidden_tools` (blocking false escalations or unauthorized writes).
3. **Multi-Run Consistency ($pass^k$) & Trajectory Stability:** Executes each test case $N$ times (`runs_per_case=3`), classifying cases as `PASS` (3/3), `FLAKY` (1/3 or 2/3), or `FAIL` (0/3), while checking whether the tool execution sequence stays stable across runs.
4. **Structured LLM-as-a-Judge (`Pydantic`):** Uses `gemini-3.5-flash` with JSON schema enforcement (`JudgeVerdict`) to grade **Tone**, **Clarity**, and **Grounded Reasoning** on a 1–5 scale against per-case rubrics.

## Repository Structure
- `eval_suite.py` — Reusable evaluation engine (`evaluate_agent`) and structured Gemini judge.
- `example_agent.py` — Sample Supply Chain Triage Agent returning standardized telemetry (`response`, `tools_called`, `latency_sec`).
- `run_eval.py` — CLI runner executing a multi-case suite across 3 runs per case and exporting `eval_scorecard.csv`.
- `requirements.txt` — Python dependencies.

## Quickstart

### 1. Clone and Install
```bash
git clone https://github.com/tuoyo-lang/llm-agent-eval-harness.git
cd llm-agent-eval-harness
pip install -r requirements.txt
```

### 2. Set Your API Key
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### 3. Run the Evaluation Suite
```bash
python run_eval.py
```

## Integrating Your Own Agent
Wrap any tool-calling agent so it returns a standardized dictionary:
```python
{
    "response": "Final text answer...",
    "tools_called": ["tool_a", "tool_b"],
    "latency_sec": 1.42
}
```
Then pass your function and test dataset into `evaluate_agent()`:
```python
from eval_suite import evaluate_agent

df = evaluate_agent(
    agent_fn=my_custom_agent,
    dataset=MY_TEST_CASES,
    runs_per_case=3,
    judge_client=client,  # Optional: omit for fast deterministic-only runs
)
```
