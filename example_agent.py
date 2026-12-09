import os
import time
import json
from google import genai
from google.genai import types
from google.genai.errors import ClientError

MOCK_SHIPMENTS = {
    "SHP-101": {"sku": "SKU-A1", "delay_days": 5, "units_on_hand": 40, "daily_burn_rate": 15},
    "SHP-102": {"sku": "SKU-B2", "delay_days": 0, "units_on_hand": 300, "daily_burn_rate": 20},
}


def check_shipment_status(shipment_id: str) -> str:
    """Return delay and inventory metrics for a shipment ID."""
    data = MOCK_SHIPMENTS.get(shipment_id.upper())
    if not data:
        return json.dumps({"error": f"Shipment {shipment_id} not found"})
    days_left = round(data["units_on_hand"] / data["daily_burn_rate"], 1)
    return json.dumps({**data, "days_of_stock_left": days_left})


def escalate_shipment(shipment_id: str, reason: str) -> str:
    """Log an escalation ticket for an at-risk shipment."""
    return json.dumps({"status": "ESCALATED", "shipment_id": shipment_id, "reason": reason})


TOOL_MAP = {
    "check_shipment_status": check_shipment_status,
    "escalate_shipment": escalate_shipment,
}

SYSTEM_PROMPT = (
    "You are a Supply Chain Triage Agent. Always call check_shipment_status first. "
    "Always include the shipment ID in your response. "
    "If the shipment is not found, stop and respond with [NOT_FOUND] followed by a brief sentence naming the shipment ID. "
    "If delay_days > 0 and days_of_stock_left < 5, call escalate_shipment and respond with [ESCALATED] followed by a brief summary stating the exact delay_days and days_of_stock_left. "
    "Otherwise respond with [HEALTHY] followed by a brief summary stating the exact delay_days and days_of_stock_left."
)


def _generate_with_retry(client, model_id, contents, config, retries=3):
    for attempt in range(retries):
        try:
            return client.models.generate_content(model=model_id, contents=contents, config=config)
        except ClientError as e:
            if "429" in str(e) and attempt < retries - 1:
                print("Rate limit hit (429). Waiting 20s before retrying...")
                time.sleep(20)
            else:
                raise


def run_supply_chain_agent(prompt: str, model_id: str = "gemini-3.5-flash-lite", max_steps: int = 5) -> dict:
    """Execute the tool-calling loop and return standardized telemetry for evaluation."""
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    start = time.time()
    tools_called = []

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=list(TOOL_MAP.values()),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

    for _ in range(max_steps):
        response = _generate_with_retry(client, model_id, contents, config)
        contents.append(response.candidates[0].content)

        if not response.function_calls:
            return {
                "response": response.text,
                "tools_called": tools_called,
                "latency_sec": round(time.time() - start, 2),
            }

        parts = []
        for fc in response.function_calls:
            tools_called.append(fc.name)
            out = TOOL_MAP[fc.name](**dict(fc.args))
            parts.append(types.Part.from_function_response(name=fc.name, response={"result": out}))
        contents.append(types.Content(role="user", parts=parts))

    return {
        "response": "MAX_STEPS_EXCEEDED",
        "tools_called": tools_called,
        "latency_sec": round(time.time() - start, 2),
    }
