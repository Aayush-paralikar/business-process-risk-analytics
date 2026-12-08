"""Configuration loader and validator for explainable AP risk rules."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "risk_rules.json"

VALID_SEVERITIES = {"Low", "Medium", "High", "Critical"}
REQUIRED_RULE_FIELDS = {"enabled", "category", "severity", "points", "description"}


class ConfigValidationError(ValueError):
    """Raised when the risk rules configuration file is missing, malformed, or invalid."""


def validate_risk_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate structure, types, and numeric bounds of a risk rules configuration."""
    if not isinstance(config, dict):
        raise ConfigValidationError("Configuration root must be a JSON object.")

    if "rules" not in config or not isinstance(config["rules"], dict) or not config["rules"]:
        raise ConfigValidationError("Configuration must contain a non-empty 'rules' dictionary.")

    if "risk_tiers" not in config or not isinstance(config["risk_tiers"], dict):
        raise ConfigValidationError("Configuration must contain a 'risk_tiers' dictionary.")

    tiers = config["risk_tiers"]
    for key in ("low_max", "medium_max", "high_max"):
        if key not in tiers:
            raise ConfigValidationError(f"risk_tiers is missing required threshold '{key}'.")
        val = tiers[key]
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ConfigValidationError(f"risk_tiers['{key}'] must be numeric.")

    low_max = float(tiers["low_max"])
    medium_max = float(tiers["medium_max"])
    high_max = float(tiers["high_max"])
    if not (0 < low_max < medium_max < high_max < 100):
        raise ConfigValidationError(
            "risk_tiers must satisfy 0 < low_max < medium_max < high_max < 100."
        )

    numeric_bounds: dict[str, tuple[float, bool]] = {
        "window_days": (1, True),
        "modified_z_threshold": (0.1, False),
        "iqr_multiplier": (0.1, False),
        "min_category_samples": (3, True),
        "hard_amount_threshold": (1.0, False),
        "amount_threshold": (0.0, False),
        "tolerance": (0.0, False),
    }

    for rule_id, rule in config["rules"].items():
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ConfigValidationError("Rule identifiers must be non-empty strings.")
        if not isinstance(rule, dict):
            raise ConfigValidationError(f"Rule '{rule_id}' must be a JSON object.")

        missing = REQUIRED_RULE_FIELDS - set(rule.keys())
        if missing:
            raise ConfigValidationError(
                f"Rule '{rule_id}' is missing required fields: {sorted(missing)}."
            )

        if not isinstance(rule["enabled"], bool):
            raise ConfigValidationError(f"Rule '{rule_id}.enabled' must be a boolean.")
        if not isinstance(rule["category"], str) or not rule["category"].strip():
            raise ConfigValidationError(f"Rule '{rule_id}.category' must be a non-empty string.")
        if rule["severity"] not in VALID_SEVERITIES:
            raise ConfigValidationError(
                f"Rule '{rule_id}.severity' must be one of {sorted(VALID_SEVERITIES)}."
            )
        points = rule["points"]
        if not isinstance(points, (int, float)) or isinstance(points, bool) or not (0 <= points <= 100):
            raise ConfigValidationError(
                f"Rule '{rule_id}.points' must be a number between 0 and 100."
            )
        if not isinstance(rule["description"], str) or not rule["description"].strip():
            raise ConfigValidationError(f"Rule '{rule_id}.description' must be a non-empty string.")

        for param, (min_val, must_be_int) in numeric_bounds.items():
            if param in rule:
                pval = rule[param]
                if isinstance(pval, bool) or not isinstance(pval, (int, float)):
                    raise ConfigValidationError(f"Rule '{rule_id}.{param}' must be numeric.")
                if must_be_int and not isinstance(pval, int):
                    raise ConfigValidationError(f"Rule '{rule_id}.{param}' must be an integer.")
                if pval < min_val:
                    raise ConfigValidationError(
                        f"Rule '{rule_id}.{param}' must be >= {min_val}."
                    )

    return copy.deepcopy(config)


def load_risk_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the JSON business risk rules configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Risk rules configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Invalid JSON in risk configuration '{path}': {exc}") from exc

    return validate_risk_config(parsed)


def classify_risk_tier(score: float | int, risk_tiers: dict[str, Any]) -> str:
    """Map a numeric composite score (0-100) to an audit risk tier."""
    if score <= 0:
        return "No Issues Flagged"
    if score <= float(risk_tiers["low_max"]):
        return "Low"
    if score <= float(risk_tiers["medium_max"]):
        return "Medium"
    if score <= float(risk_tiers["high_max"]):
        return "High"
    return "Critical"
