"""
Pre-action validator that catches 'silent omission' bugs.

Problem
-------
A user says "Put the red_apple in the green_box on the shelf" but no shelf
exists in `ENVIRONMENT.md`. The Planner LLM silently drops "on the shelf"
from its tool call, runs `put_down(target=red_apple, location=green_box)`,
and reports success — leaving the user unaware their full instruction was
not honoured.

Strategy
--------
Before the Embodied tool dispatches an action:
1. Read the latest user message from the session log.
2. Extract every object/location key the scene currently knows about
   (from `scene_graph.nodes`, `objects`, and edge targets).
3. Scan the user message for noun phrases that follow a spatial
   preposition (`on`, `in`, `into`, …). Any noun that the scene does not
   know about is treated as a *missing reference*.
4. If anything is missing, reject the action and write a Lesson entry.

The validator is intentionally conservative: it only flags nouns that
appear in clearly spatial/positional context, and it expands scene keys
into many recognisable forms (`red_apple` → `red`, `apple`, `red apple`)
to minimise false positives.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ENV_JSON_BLOCK_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)

# Spatial prepositions that signal a noun-of-interest follows.
_SPATIAL_PREPS = (
    "on", "in", "into", "onto", "to", "from", "at",
    "above", "below", "beside", "near", "next",
)

# Words that are never themselves object references.
_STOP_WORDS: frozenset[str] = frozenset({
    "the", "a", "an", "this", "that", "these", "those",
    "and", "or", "but", "now", "then", "next", "back", "again",
    "is", "it", "they", "them", "i", "me", "my", "you", "your",
    "please", "can", "could", "would", "should", "will", "shall",
    "pick", "put", "place", "move", "push", "pull", "grasp", "drop",
    "first", "last", "left", "right", "front",
    "instead", "also", "too", "of", "by", "for", "with",
})

# World-implicit entities that the scene_graph does not always model
# explicitly but that humans freely reference. Treat as recognisable.
_IMPLICIT_WORLD_ENTITIES: frozenset[str] = frozenset({
    "floor", "ground", "table", "desk", "surface",
    "hand", "gripper", "arm", "base", "side", "top", "bottom", "edge",
    "scene", "environment", "robot",
})


def extract_scene_keys(env_md_text: str) -> set[str]:
    """Return all object/location identifiers present in ENVIRONMENT.md."""
    if not env_md_text:
        return set()
    match = _ENV_JSON_BLOCK_RE.search(env_md_text)
    if not match:
        return set()
    try:
        doc = json.loads(match.group(1))
    except json.JSONDecodeError:
        return set()
    if not isinstance(doc, dict):
        return set()

    keys: set[str] = set()

    sg = doc.get("scene_graph") or {}
    for node in sg.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        for field in ("object_key", "class", "id"):
            value = node.get(field)
            if isinstance(value, str):
                keys.add(value)
    for edge in sg.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        for field in ("source", "target"):
            value = edge.get(field)
            if isinstance(value, str):
                keys.add(value)

    objects = doc.get("objects")
    if isinstance(objects, dict):
        keys.update(k for k in objects.keys() if isinstance(k, str))

    return keys


def _expand_to_words(scene_keys: set[str]) -> set[str]:
    """Expand keys like `red_apple` / `furniture_table` into recognisable tokens."""
    words: set[str] = set()
    for key in scene_keys:
        lowered = key.lower()
        words.add(lowered)
        words.add(lowered.replace("_", " "))
        for part in lowered.split("_"):
            if len(part) >= 2:
                words.add(part)
    words.update(_IMPLICIT_WORLD_ENTITIES)
    return words


_PREP_GROUP = "|".join(_SPATIAL_PREPS)
# Match: <prep> [det] <single noun-token>. Only the trailing noun token is
# captured; multi-word phrases like "red apple" still let through because
# `apple` (the class) will be in the recognisable set.
_REFERENCE_RE = re.compile(
    rf"\b(?:{_PREP_GROUP})\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z_]*)\b",
    re.IGNORECASE,
)


def find_missing_references(instruction: str, scene_keys: set[str]) -> list[str]:
    """Return distinct nouns in `instruction` that look like scene references but are absent.

    Empty list means the instruction is safe to dispatch.
    """
    if not instruction or not instruction.strip():
        return []

    recognisable = _expand_to_words(scene_keys)
    missing: list[str] = []
    seen: set[str] = set()

    for match in _REFERENCE_RE.finditer(instruction):
        candidate = match.group(1).lower()
        if candidate in seen or candidate in _STOP_WORDS:
            continue
        seen.add(candidate)
        if candidate in recognisable:
            continue
        missing.append(candidate)

    return missing


def latest_user_instruction(workspace: Path) -> str:
    """Return the most recent user-role message recorded in the session log.

    Falls back to an empty string when the log is unavailable or unreadable.
    """
    log_file = workspace / "sessions" / "cli_direct.jsonl"
    if not log_file.exists():
        return ""
    last_user = ""
    try:
        with open(log_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("role") != "user":
                    continue
                content = entry.get("content")
                if isinstance(content, str) and content.strip():
                    last_user = content
    except OSError:
        return last_user
    return last_user
