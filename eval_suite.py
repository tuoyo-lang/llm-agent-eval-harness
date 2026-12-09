import json
import time
import pandas as pd
from pydantic import BaseModel, Field
from google.genai import types


class JudgeVerdict(BaseModel):
    tone_score: int = Field(description="1 to 5 score for appropriate, professional, or empathetic tone.")
    clarity_score: int = Field(description="1 to 5 score for clear structure, conciseness, and readability.")
    reasoning_score: int = Field(description="1 to 5 score for logical justification grounded in tool outputs.")
    overall_score: float = Field(description="Arithmetic mean of tone, clarity, and reasoning scores (1.0 to 5.0).")
    critique: str = Field(description="Concise 1-2 sentence explanation of strengths or flaws.")


JUDGE_SYSTEM_PROMPT = """
You are an impartial AI Quality Assurance Judge.
Evaluate the AI Agent's final response against the User Prompt, the Tools Called, and the Grading Rubric.
Score strictly on a 1 to 5 scale (1 = poor/hallucinated, 3 = acceptable, 5 = exemplary).
Calculate overall_score as the exact arithmetic mean of tone_score, clarity_score, and reasoning_score rounded to 1 decimal place.
"""


def _grade_with_llm(
    judge_client,
    judge_model: str,
    prompt: str,
    response_text: str,
    tools_called: list,
    rubric: str,
) -> JudgeVerdict:
    """Use Gemini Structured Outputs to grade qualitative response quality."""
    eval_payload = (
        f"USER PROMPT:\n{prompt}\n\n"
        f"TOOLS CALLED BY AGENT:\n{tools_called}\n\n"
        f"GRADING RUBRIC:\n{rubric}\n\n"
        f"AGENT FINAL RESPONSE:\n{response_text}"
    )

    res = judge_client.models.generate_content(
        model=judge_model,
        contents=eval_payload,
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=JudgeVerdict,
            temperature=0.0,
        ),
    )
    return res.parsed if res.parsed else JudgeVerdict(**json.loads(res.text))


def evaluate_agent(
    agent_fn,
    dataset: list,
    runs_per_case: int = 3,
    judge_client=None,
    judge_model: str = "gemini-3.5-flash",
    min_judge_score: float = 4.0,
    pause_between_runs_sec: float = 0.0,
    output_csv: str = "eval_scorecard.csv",
) -> pd.DataFrame:
    """Run multi-turn consistency checks combining deterministic assertions and optional LLM-as-a-Judge grading."""
    results = []
    total_runs = 0
    total_passes = 0

    default_rubric = (
        "Evaluate whether the response has an appropriate tone, clear formatting, "
        "and logical reasoning grounded in the tool results."
    )

    for tc in dataset:
        passes = 0
        latencies = []
        tool_sequences = []
        judge_scores = []
        last_critique = "N/A"
        failure_reasons = set()

        for run_idx in range(runs_per_case):
            if pause_between_runs_sec > 0 and (total_runs > 0):
                time.sleep(pause_between_runs_sec)

            total_runs += 1
            out = agent_fn(tc["prompt"])
            text = out["response"]
            called = out["tools_called"]

            latencies.append(out["latency_sec"])
            tool_sequences.append(tuple(called))

            # 1. Deterministic Code & Tool Assertions
            tag_ok = tc["expected_tag"] in text if tc.get("expected_tag") else True
            req_ok = all(t in called for t in tc["required_tools"])
            forbid_ok = all(t not in called for t in tc["forbidden_tools"])
            val_ok = tc["must_contain"] in text if tc.get("must_contain") else True

            # 2. Optional LLM-as-a-Judge Qualitative Check
            judge_ok = True
            if judge_client is not None:
                rubric = tc.get("rubric", default_rubric)
                verdict = _grade_with_llm(judge_client, judge_model, tc["prompt"], text, called, rubric)
                judge_scores.append(verdict.overall_score)
                last_critique = verdict.critique
                if verdict.overall_score < min_judge_score:
                    judge_ok = False
                    failure_reasons.add(f"Low judge score ({verdict.overall_score}/5.0): {verdict.critique}")

            if tag_ok and req_ok and forbid_ok and val_ok and judge_ok:
                passes += 1
                total_passes += 1
            else:
                if not tag_ok:
                    failure_reasons.add(f"Missing tag {tc['expected_tag']}")
                if not req_ok:
                    failure_reasons.add("Missing required tool")
                if not forbid_ok:
                    failure_reasons.add("Called forbidden tool")
                if not val_ok:
                    failure_reasons.add(f"Missing value '{tc['must_contain']}'")

        pass_rate = round((passes / runs_per_case) * 100, 1)
        tool_path_stable = len(set(tool_sequences)) == 1
        avg_latency = round(sum(latencies) / runs_per_case, 2)
        avg_judge = round(sum(judge_scores) / len(judge_scores), 2) if judge_scores else "N/A"

        if passes == runs_per_case:
            status = "PASS"
        elif passes == 0:
            status = "FAIL"
        else:
            status = "FLAKY"

        row = {
            "Test Case": tc["case_id"],
            "Runs Passed": f"{passes}/{runs_per_case}",
            "Pass Rate (%)": pass_rate,
            "Tool Path Stable": tool_path_stable,
            "Avg Latency (s)": avg_latency,
            "Status": status,
            "Failure Notes": "; ".join(sorted(failure_reasons)) if failure_reasons else "None",
        }

        if judge_client is not None:
            row["Avg Judge (/5.0)"] = avg_judge
            row["Latest Judge Critique"] = last_critique

        results.append(row)

    df = pd.DataFrame(results)
    overall_run_rate = (total_passes / total_runs) * 100 if total_runs else 0.0
    strict_consistency_rate = (df["Status"] == "PASS").mean() * 100

    print(f"Total Run Pass Rate: {overall_run_rate:.1f}% ({total_passes}/{total_runs} runs)")
    print(
        f"Strict Consistency Rate (all {runs_per_case} runs passed): "
        f"{strict_consistency_rate:.1f}% ({(df['Status'] == 'PASS').sum()}/{len(df)} cases)"
    )

    df.to_csv(output_csv, index=False)
    return df
