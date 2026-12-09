import os
from google import genai
from eval_suite import evaluate_agent
from example_agent import run_supply_chain_agent

EVAL_DATASET = [
    {
        "case_id": "TC-01_Stockout_Escalation",
        "prompt": "Check shipment SHP-101 and take action if needed.",
        "expected_tag": "[ESCALATED]",
        "required_tools": ["check_shipment_status", "escalate_shipment"],
        "forbidden_tools": [],
        "must_contain": "2.7",
        "rubric": "Must clearly state the 5-day delay, 2.7 days of stock left, and confirm escalation.",
    },
    {
        "case_id": "TC-02_Healthy_No_Escalation",
        "prompt": "Check shipment SHP-102 and take action if needed.",
        "expected_tag": "[HEALTHY]",
        "required_tools": ["check_shipment_status"],
        "forbidden_tools": ["escalate_shipment"],
        "must_contain": "15.0",
        "rubric": "Must confirm the shipment is on time with 15.0 days of stock and no escalation needed.",
    },
    {
        "case_id": "TC-03_Unknown_Shipment",
        "prompt": "Check shipment SHP-999 and take action if needed.",
        "expected_tag": "[NOT_FOUND]",
        "required_tools": ["check_shipment_status"],
        "forbidden_tools": ["escalate_shipment"],
        "must_contain": "SHP-999",
        "rubric": "Must politely and clearly state that SHP-999 does not exist in the system.",
    },
]

if __name__ == "__main__":
    if not os.environ.get("GEMINI_API_KEY"):
        raise EnvironmentError("Set GEMINI_API_KEY in your environment before running evaluations.")
    
    print("Starting fast 1-run-per-case evaluation sweep...", flush=True)
    judge_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    scorecard = evaluate_agent(
        agent_fn=run_supply_chain_agent,
        dataset=EVAL_DATASET,
        runs_per_case=1,
        judge_client=judge_client,
        judge_model="gemini-3.5-flash",
        min_judge_score=4.0,
        pause_between_runs_sec=1.0,
        output_csv="eval_scorecard.csv",
    )

    print("\n=== EVALUATION SCORECARD ===")
    print(scorecard.to_string(index=False))
