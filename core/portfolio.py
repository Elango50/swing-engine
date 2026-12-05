"""Portfolio state loading and slot-capacity helpers."""

import json
from pathlib import Path
from typing import Any


DEFAULT_STATE_PATH = Path(__file__).resolve().parents[1] / "slots_state.json"


def load_slots_state(path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read portfolio state at {path}: {exc}") from exc
    if not isinstance(state.get("slots"), list) or not state["slots"]:
        raise ValueError("Portfolio state must contain at least one slot.")
    if float(state.get("slot_capital", 0)) <= 0:
        raise ValueError("Portfolio state must define positive slot_capital.")
    return state


def occupied_slots(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [slot for slot in state["slots"] if slot.get("status") == "active"]


def available_slots(state: dict[str, Any]) -> int:
    return max(0, len(state["slots"]) - len(occupied_slots(state)))


def active_position(state: dict[str, Any], slot_number: int) -> dict[str, Any]:
    for slot in state["slots"]:
        if slot.get("slot") == slot_number:
            return slot
    raise ValueError(f"Portfolio has no slot numbered {slot_number}.")
