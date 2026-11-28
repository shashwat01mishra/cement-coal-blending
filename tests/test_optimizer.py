"""Basic sanity checks for the optimizer module and its configuration."""

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def test_optimizer_module_imports():
    """Optimizer public API should be importable."""
    from src.optimizer import evaluate_constraints, optimize_blend

    assert callable(optimize_blend)
    assert callable(evaluate_constraints)


def test_config_has_valid_blend_and_operational_constraints():
    """Config must define sane blend bounds and operational limits."""
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    blend = config["blend_constraints"]
    limits = config["operational_limits"]

    assert 0.0 <= blend["fsa_min"] <= blend["fsa_max"] <= 1.0
    assert limits["free_lime_max"] > 0
    assert limits["shc_max"] > 0
