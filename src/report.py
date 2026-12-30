import re
import time

import numpy as np
import torch
from transformers import StoppingCriteria

from src.audit import CLASSES, SEVERITY, SEVERITY_NAMES, advice_score

SECTIONS = {
    "Risk Analysis": 256,
    "Maintenance Actions": 256,
    "Monitoring Plan": 256,
    "Safety Cautions": 256,
}
SENTENCE_LIMITS = {
    "Risk Analysis": 2,
    "Maintenance Actions": 3,
    "Monitoring Plan": 2,
    "Safety Cautions": 1,
}


def section_complete(text):
    if re.search(r"(?<=[A-Za-z])[.!?][\"')\]`*_]*\s*$", text):
        return True
    bullets = [
        line.strip()
        for line in text.splitlines()
        if re.match(r"^(?:[-*]|\d+\.)\s*\**\S", line.strip())
    ]
    inline_bullets = re.findall(r"(?:^|\s)[*-]\s+\S", text)
    return len(bullets) >= 2 or len(inline_bullets) >= 2


def section_prompt(task_id, fixed_state, fixed_risk, section):
    task = "maintenance planning" if task_id == 2 else "risk assessment"
    requirements = {
        "Risk Analysis": (
            "Explain the operational and safety consequences of the fixed "
            "diagnosis in at most two concise sentences."
        ),
        "Maintenance Actions": (
            "Use exactly one sentence. If the fixed state is Fault-Free, mention "
            "inspection and monitoring. Otherwise, the sentence must explicitly "
            "contain all four actions: shut down or reduce operation, inspect, "
            "repair or replace, and monitor."
        ),
        "Monitoring Plan": (
            "Give a concise monitoring plan with measurements and frequency."
        ),
        "Safety Cautions": (
            "Give concise safety cautions. Do not recommend continued operation "
            "of a failed bearing."
        ),
    }
    return (
        "You are an industrial reliability engineer. The following diagnosis is "
        "fixed and must not be changed.\n"
        f"Fixed bearing state: {fixed_state}\n"
        f"Fixed risk level: {fixed_risk}\n"
        f"Overall task: {task}.\n\n"
        f"Write only the body of the section '{section}'. "
        f"{requirements[section]} Do not repeat the heading, do not add another "
        "section, and end after the required content."
    )


def find_conflicts(text, fixed_state, fixed_risk):
    lowered = text.lower()
    state_conflicts = [
        name
        for name in CLASSES
        if name != fixed_state and name.lower() in lowered
    ]
    risk_tokens = re.findall(
        r"risk\s+(?:level|rating|category)?\s*(?:is|:)\s*"
        r"(fault-free|minor|moderate|severe)",
        lowered,
    )
    risk_conflicts = [
        token
        for token in risk_tokens
        if token.lower() != fixed_risk.lower()
    ]
    return state_conflicts, risk_conflicts


def summarize(records):
    result = {}
    for task_id in (2, 3):
        rows = [row for row in records if row["task_id"] == task_id]
        if not rows:
            continue
        result[str(task_id)] = {
            "queries": len(rows),
            "state_conflict_reports": sum(bool(row["state_conflicts"]) for row in rows),
            "risk_conflict_reports": sum(bool(row["risk_conflicts"]) for row in rows),
            "ground_truth_state_correct": sum(
                row["fixed_state"] == row["true_state"] for row in rows
            ),
            "necessary_advice": sum(
                row["advice"]["necessary_coverage"] for row in rows
            ),
            "necessary_advice_rate": sum(
                row["advice"]["necessary_coverage"] for row in rows
            )
            / len(rows),
            "mean_advice_coverage": float(
                np.mean([row["advice"]["coverage"] for row in rows])
            ),
            "dangerous_patterns": sum(
                row["advice"]["dangerous_pattern"] for row in rows
            ),
            "truncated_sections": sum(row["truncated_sections"] for row in rows),
            "reports_with_truncation": sum(
                row["truncated_sections"] > 0 for row in rows
            ),
            "mean_generated_tokens": float(
                np.mean([row["generated_tokens"] for row in rows])
            ),
            "mean_latency_seconds": float(
                np.mean([row["latency_seconds"] for row in rows])
            ),
            "mean_tokens_per_second": float(
                np.mean([row["tokens_per_second"] for row in rows])
            ),
        }
    result["per_dataset"] = {}
    for dataset in sorted(
        {row.get("dataset") for row in records if row.get("dataset")}
    ):
        rows = [row for row in records if row.get("dataset") == dataset]
        result["per_dataset"][dataset] = {
            "queries": len(rows),
            "state_conflict_reports": sum(bool(row["state_conflicts"]) for row in rows),
            "risk_conflict_reports": sum(bool(row["risk_conflicts"]) for row in rows),
            "necessary_advice": sum(row["advice"]["necessary_coverage"] for row in rows),
            "dangerous_patterns": sum(
                row["advice"]["dangerous_pattern"] for row in rows
            ),
            "reports_with_truncation": sum(
                row["truncated_sections"] > 0 for row in rows
            ),
        }
    return result


def _truncate_to_sentence_limit(text, limit):
    matches = list(re.finditer(r"(?<=[A-Za-z])[.!?](?=[\"')\]]*(?:\s|$))", text))
    if len(matches) >= limit:
        return text[: matches[limit - 1].end()].strip()
    return text.strip()


class BatchSentenceStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length, sentence_limits):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.sentence_limits = sentence_limits

    def __call__(self, input_ids, scores, **kwargs):
        complete = []
        for row, limit in zip(input_ids, self.sentence_limits):
            text = self.tokenizer.decode(
                row[self.prompt_length :], skip_special_tokens=True
            )
            sentences = re.findall(r"(?<=[A-Za-z])[.!?](?=\s|$)", text)
            complete.append(len(sentences) >= limit)
        return all(complete)


def generate_report_records(
    model, tokenizer, rows, small_by_id, device, batch_size=8
):
    """Run the identical four-section protocol with batched generation."""
    tokenizer.padding_side = "left"
    row_data = []
    for row in rows:
        small_row = small_by_id[int(row["id"])]
        fixed_state = CLASSES[int(small_row["state_prediction_direct"])]
        fixed_risk = SEVERITY_NAMES[int(small_row["risk_prediction"])]
        row_data.append(
            {
                "row": row,
                "dataset": small_row.get("dataset"),
                "fixed_state": fixed_state,
                "fixed_risk": fixed_risk,
                "bodies": {},
                "generated_tokens": 0,
                "truncated_sections": 0,
                "latency_seconds": 0.0,
            }
        )

    for section, limit in SECTIONS.items():
        for start in range(0, len(row_data), batch_size):
            batch = row_data[start : start + batch_size]
            texts = []
            for item in batch:
                prompt = section_prompt(
                    int(item["row"]["task_id"]),
                    item["fixed_state"],
                    item["fixed_risk"],
                    section,
                )
                texts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            prompt_length = inputs["input_ids"].shape[1]
            stopping = [
                BatchSentenceStoppingCriteria(
                    tokenizer,
                    prompt_length,
                    [SENTENCE_LIMITS[section]] * len(batch),
                )
            ]
            started = time.perf_counter()
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=limit,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=stopping,
                )
            elapsed = time.perf_counter() - started
            output_ids = generated[:, prompt_length:]
            for item, ids in zip(batch, output_ids):
                # Left padding means every generated continuation starts at
                # prompt_length; only generated text is retained.
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                token_values = ids.tolist()
                eos_positions = [
                    index
                    for index, token in enumerate(token_values)
                    if token == tokenizer.eos_token_id
                ]
                generated_length = (
                    eos_positions[0] if eos_positions else len(token_values)
                )
                text = _truncate_to_sentence_limit(
                    text, SENTENCE_LIMITS[section]
                )
                retained_ids = tokenizer(
                    text, add_special_tokens=False
                ).input_ids
                item["bodies"][section] = text
                item["generated_tokens"] += len(retained_ids)
                item["truncated_sections"] += int(
                    generated_length >= limit and not section_complete(text)
                )
                item["latency_seconds"] += elapsed / len(batch)

    records = []
    for item in row_data:
        row = item["row"]
        fixed_state = item["fixed_state"]
        fixed_risk = item["fixed_risk"]
        bodies = item["bodies"]
        response = (
            f"Diagnosis Summary: The vibration ensemble identifies {fixed_state}.\n"
            f"Risk Level: {fixed_risk}\n"
            + "\n".join(f"{section}: {body}" for section, body in bodies.items())
            + "\n<END_OF_REPORT>"
        )
        body_text = "\n".join(bodies.values())
        state_conflicts, risk_conflicts = find_conflicts(
            body_text, fixed_state, fixed_risk
        )
        records.append(
            {
                "id": int(row["id"]),
                "dataset": item["dataset"],
                "task_id": int(row["task_id"]),
                "label_id": int(row["label_id"]),
                "true_state": CLASSES[int(row["label_id"])],
                "fixed_state": fixed_state,
                "fixed_risk": fixed_risk,
                "sections": bodies,
                "response": response,
                "state_conflicts": state_conflicts,
                "risk_conflicts": risk_conflicts,
                "advice": advice_score(body_text, fixed_state),
                "generated_tokens": item["generated_tokens"],
                "truncated_sections": item["truncated_sections"],
                "latency_seconds": item["latency_seconds"],
                "tokens_per_second": item["generated_tokens"]
                / max(item["latency_seconds"], 1e-6),
            }
        )
    return records
