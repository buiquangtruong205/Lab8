"""
Run this file directly to compare 4 AIoT decision methods:

1. Sensor only
2. Sensor + previous AI models
3. Sensor + previous AI models + mock LLM
4. Sensor + previous AI models + selected LLM provider (api or local)

Examples:
    python sosanh.py
    python sosanh.py --fourth-mode local --model qwen3:0.6b
    python sosanh.py --fourth-mode api --api-key YOUR_GROQ_KEY
    python sosanh.py --mode local --output-json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

from app import (
    OUTPUT_DIR,
    SCENARIOS,
    build_context_packet,
    now_iso,
    reason_with_llm,
    sensor_ai_decision,
    sensor_only_decision,
    write_csv_row,
)


# Ground truth labels for each timeline step.
GROUND_TRUTH_RISK = {
    "lab_overcrowded_high_co2": ["LOW", "MEDIUM", "MEDIUM", "HIGH", "CRITICAL"],
    "fire_alarm_conflict": ["LOW", "LOW", "MEDIUM", "MEDIUM", "CRITICAL"],
    "fall_or_bending_ambiguity": ["LOW", "MEDIUM", "HIGH", "HIGH", "CRITICAL"],
    "ppe_danger_zone": ["LOW", "LOW", "CRITICAL", "CRITICAL"],
    "greenhouse_leaf_disease_risk": ["LOW", "MEDIUM", "MEDIUM", "HIGH"],
}

LABELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def accuracy_score_manual(y_true: List[str], y_pred: List[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for expected, predicted in zip(y_true, y_pred) if expected == predicted)
    return correct / len(y_true)


def macro_f1_score_manual(y_true: List[str], y_pred: List[str], labels: List[str]) -> float:
    f1_scores = []

    for label in labels:
        tp = sum(1 for expected, predicted in zip(y_true, y_pred) if expected == label and predicted == label)
        fp = sum(1 for expected, predicted in zip(y_true, y_pred) if expected != label and predicted == label)
        fn = sum(1 for expected, predicted in zip(y_true, y_pred) if expected == label and predicted != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores)


def compare_four_methods(fourth_mode: str = "api") -> Dict[str, Any]:
    y_true: List[str] = []
    fourth_method_name = f"sensor_ai_llm_{fourth_mode}"
    if fourth_method_name == "sensor_ai_llm_mock":
        fourth_method_name = "sensor_ai_llm_mock_repeat"

    predictions: Dict[str, List[str]] = {
        "sensor_only": [],
        "sensor_plus_ai_models": [],
        "sensor_ai_llm_mock": [],
        fourth_method_name: [],
    }
    details = []

    for scenario_id, scenario in SCENARIOS.items():
        expected_list = GROUND_TRUTH_RISK.get(scenario_id, [])

        for step, sensors in enumerate(scenario["timeline"]):
            if step >= len(expected_list):
                continue

            expected = expected_list[step]
            y_true.append(expected)

            sensor_dec = sensor_only_decision(sensors, scenario_id)
            ai_dec = sensor_ai_decision(sensors, scenario_id)

            context = build_context_packet(sensors, scenario_id)
            mock_llm_dec = reason_with_llm(context, mode="mock")
            mock_llm_risk = mock_llm_dec["final_decision"]["risk_level"]

            fourth_context = build_context_packet(sensors, scenario_id)
            fourth_llm_dec = reason_with_llm(fourth_context, mode=fourth_mode)
            fourth_llm_risk = fourth_llm_dec["final_decision"]["risk_level"]

            predictions["sensor_only"].append(sensor_dec["risk_level"])
            predictions["sensor_plus_ai_models"].append(ai_dec["risk_level"])
            predictions["sensor_ai_llm_mock"].append(mock_llm_risk)
            predictions[fourth_method_name].append(fourth_llm_risk)

            details.append(
                {
                    "scenario_id": scenario_id,
                    "step": step,
                    "expected": expected,
                    "sensor_only": sensor_dec["risk_level"],
                    "sensor_plus_ai_models": ai_dec["risk_level"],
                    "sensor_ai_llm_mock": mock_llm_risk,
                    fourth_method_name: fourth_llm_risk,
                    "mock_llm_provider": mock_llm_dec["provider"],
                    "mock_llm_latency_ms": mock_llm_dec["latency_ms"],
                    "fourth_llm_provider": fourth_llm_dec["provider"],
                    "fourth_llm_latency_ms": fourth_llm_dec["latency_ms"],
                }
            )

    results = []
    for method_name, y_pred in predictions.items():
        accuracy = accuracy_score_manual(y_true, y_pred)
        macro_f1 = macro_f1_score_manual(y_true, y_pred, LABELS)
        results.append(
            {
                "method": method_name,
                "accuracy": round(accuracy, 4),
                "macro_f1": round(macro_f1, 4),
            }
        )

    best_by_accuracy = max(results, key=lambda item: item["accuracy"])
    best_by_f1 = max(results, key=lambda item: item["macro_f1"])

    summary = {
        "mode": fourth_mode,
        "fourth_mode": fourth_mode,
        "fourth_method": fourth_method_name,
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen3:0.6b"),
        "api_model": os.getenv("GROQ_MODEL", os.getenv("LLM_API_MODEL", "llama-3.1-8b-instant")),
        "total_samples": len(y_true),
        "labels": LABELS,
        "results": results,
        "best_by_accuracy": best_by_accuracy,
        "best_by_macro_f1": best_by_f1,
        "details": details,
    }

    write_outputs(summary)
    return summary


def write_outputs(summary: Dict[str, Any]) -> None:
    write_csv_row(
        OUTPUT_DIR / "benchmark4_summary.csv",
        {
            "timestamp": now_iso(),
            "mode": summary["fourth_mode"],
            "fourth_method": summary["fourth_method"],
            "ollama_model": summary["ollama_model"],
            "api_model": summary["api_model"],
            "total_samples": summary["total_samples"],
            "best_accuracy_method": summary["best_by_accuracy"]["method"],
            "best_accuracy": summary["best_by_accuracy"]["accuracy"],
            "best_f1_method": summary["best_by_macro_f1"]["method"],
            "best_macro_f1": summary["best_by_macro_f1"]["macro_f1"],
        },
    )

    for row in summary["details"]:
        write_csv_row(
            OUTPUT_DIR / "benchmark4_details.csv",
            {
                "timestamp": now_iso(),
                "mode": summary["fourth_mode"],
                **row,
            },
        )


def print_report(summary: Dict[str, Any], output_json: bool = False) -> None:
    if output_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    print("=== SO SANH 4 PHUONG PHAP AIoT ===")
    print(f"Fourth mode: {summary['fourth_mode']}")
    print(f"Fourth method: {summary['fourth_method']}")
    if summary["fourth_mode"] == "local":
        print(f"Ollama model: {summary['ollama_model']}")
    if summary["fourth_mode"] == "api":
        print(f"API model: {summary['api_model']}")
    print(f"Total samples: {summary['total_samples']}")
    print()
    print(f"{'Method':28} {'Accuracy':>10} {'Macro F1':>10}")
    print("-" * 52)
    for row in summary["results"]:
        print(f"{row['method']:28} {row['accuracy']:>10.4f} {row['macro_f1']:>10.4f}")
    print()
    print(
        "Best accuracy: "
        f"{summary['best_by_accuracy']['method']} "
        f"({summary['best_by_accuracy']['accuracy']:.4f})"
    )
    print(
        "Best macro F1: "
        f"{summary['best_by_macro_f1']['method']} "
        f"({summary['best_by_macro_f1']['macro_f1']:.4f})"
    )
    print()
    print(f"Saved: {OUTPUT_DIR / 'benchmark4_summary.csv'}")
    print(f"Saved: {OUTPUT_DIR / 'benchmark4_details.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare 4 AIoT decision methods.")
    parser.add_argument(
        "--mode",
        choices=["mock", "local", "api"],
        default=None,
        help="Deprecated alias for --fourth-mode.",
    )
    parser.add_argument(
        "--fourth-mode",
        choices=["local", "api"],
        default=os.getenv("FOURTH_LLM_MODE", os.getenv("LLM_MODE", "api")),
        help="Fourth method LLM provider. Default: env FOURTH_LLM_MODE, env LLM_MODE, or api.",
    )
    parser.add_argument(
        "--output-json",
        action="store_true",
        help="Print full benchmark result as JSON.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", "qwen3:0.6b"),
        help="Ollama model for --mode local. Default: qwen3:0.6b.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("GROQ_API_KEY", os.getenv("LLM_API_KEY", "")),
        help="Groq API key for --mode api.",
    )
    parser.add_argument(
        "--api-model",
        default=os.getenv("GROQ_MODEL", os.getenv("LLM_API_MODEL", "llama-3.1-8b-instant")),
        help="Groq/OpenAI-compatible model for --mode api.",
    )
    parser.add_argument(
        "--timeout-sec",
        default=os.getenv("LLM_TIMEOUT_SEC", "10"),
        help="Timeout per local/API LLM call. Default: 10.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["OLLAMA_MODEL"] = args.model
    if args.api_key:
        os.environ["GROQ_API_KEY"] = args.api_key
    os.environ["GROQ_MODEL"] = args.api_model
    os.environ["LLM_TIMEOUT_SEC"] = str(args.timeout_sec)
    fourth_mode = args.mode or args.fourth_mode
    result = compare_four_methods(fourth_mode=fourth_mode)
    print_report(result, output_json=args.output_json)
