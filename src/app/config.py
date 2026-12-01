"""Read the YAML settings from config/ (all settings live there, not in the code)."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]          # project folder


def load_config(name):
    """load_config("app") -> dict with the settings of config/app.yaml"""
    with open(ROOT / "config" / f"{name}.yaml", encoding="utf-8") as f:
        # safe_load: it reads plain values only (numbers, texts, lists) and never runs code from the file
        return yaml.safe_load(f)
