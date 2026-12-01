"""Boundary parsing for structured responses returned by language models."""

import json
import logging
import re

from pyharness import outcomes

logger = logging.getLogger(__name__)

# Keys that identify a response envelope (a finding, a review verdict, a strategist decision).
_CORE_KEYS = frozenset({"decision", "status", "verdict"})
# Keys of an answer that wraps items. An object holding items under one of them is preferred over any other one in the
# same response: a stray example with a "status" must not replace the answer. An empty wrapper gets no preference.
_ENVELOPE_KEYS = ("function_verdicts", "findings", "reviews")
_MAX_REPAIR_STEPS = 60


def _collapse_stray_commas(text: str) -> str:
    """Drop a comma that directly follows another comma or an opening '[' / '{' (``[1,,2]``, ``],,"key"``).

    Strings are left alone, so a ",," inside a value survives. Applied only to text that already failed to parse."""
    result: list[str] = []
    in_string = escape = False
    previous = ""  # last significant (non-whitespace) character written outside a string
    for character in text:
        if in_string:
            result.append(character)
            if escape:
                escape = False
            elif character == "\\":
                escape = True
            elif character == '"':
                in_string = False
            continue
        if character == ",":
            if previous in {",", "[", "{"}:
                continue
            previous = ","
        elif not character.isspace():
            previous = character
            in_string = character == '"'
        result.append(character)
    return "".join(result)


def _strip_trailing_commas(text: str) -> str:
    """Repair comma quirks LLMs emit: doubled or leading commas, and commas directly preceding '}' or ']'."""
    return re.sub(r",\s*([}\]])", r"\1", _collapse_stray_commas(text))


def _open_structures(text: str) -> tuple[bool, bool, str]:
    """Return (inside a string, ends on a pending backslash, closers needed to balance ``text``)."""
    stack: list[str] = []
    in_string = escape = False
    for character in text:
        if in_string:
            if escape:
                escape = False
            elif character == "\\":
                escape = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "{[":
            stack.append("}" if character == "{" else "]")
        elif character in "}]" and stack:
            stack.pop()
    return in_string, escape, "".join(reversed(stack))


def _repair_truncated(fragment: str) -> dict | None:
    """Close an object that stopped mid-output, dropping the one element that was cut off.

    The result is a valid but possibly incomplete object; the caller's contract validation still decides
    whether it is usable."""
    cut = len(fragment)
    for _ in range(_MAX_REPAIR_STEPS):
        head = fragment[:cut]
        in_string, escape, closers = _open_structures(head)
        if escape:
            head = head[:-1]
        candidate = head + ('"' if in_string else "") + closers
        try:
            value = json.loads(_strip_trailing_commas(candidate))
        except json.JSONDecodeError:
            boundary = max(head.rfind(","), head.rfind("{"), head.rfind("["))
            if boundary <= 0:
                return None
            cut = boundary  # drop the cut-off element entirely, never keep an invented empty one
            continue
        return value if isinstance(value, dict) and value else None
    return None


def _holds_items(value: dict) -> bool:
    """True when ``value`` wraps at least one item object, listed or keyed by reference."""
    for key in _ENVELOPE_KEYS:
        wrapped = value.get(key)
        entries = wrapped.values() if isinstance(wrapped, dict) else wrapped if isinstance(wrapped, list) else ()
        if any(isinstance(entry, dict) for entry in entries):
            return True
    return False


def extract_json_object(response_text: str, repair: bool | None = None) -> dict:
    """Extract one JSON object from a raw or Markdown-wrapped model response.

    When the output ends inside an unclosed object (a truncated answer) it is closed and returned if
    ``repair`` is true; by default that happens only when the active stage saw a length-limited response."""
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("empty_response: model returned no structured content")

    def _decode(candidate: str) -> dict:
        candidate = candidate.strip()
        if not candidate:
            raise ValueError("empty response")
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            decoded = json.loads(_strip_trailing_commas(candidate))
        if not isinstance(decoded, dict):
            raise ValueError("LLM response must be a JSON object")
        return decoded

    try:
        return _decode(response_text)
    except json.JSONDecodeError:
        pass

    cleaned = response_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return _decode(cleaned)
    except (ValueError, json.JSONDecodeError):
        pass

    # Collect every balanced top-level {...} block; the last one that decodes wins, which skips
    # narrative "{" text before the real payload. An object that never closes is a truncated answer.
    brace_count = 0
    in_string = False
    escape_next = False
    start_index = None
    candidates = []
    for index in range(len(cleaned)):
        character = cleaned[index]
        if escape_next:
            escape_next = False
            continue
        if character == "\\":
            escape_next = True
            continue
        if character == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if character == "{":
            if brace_count == 0:
                start_index = index
            brace_count += 1
        elif character == "}":
            brace_count -= 1
            if brace_count == 0 and start_index is not None:
                candidates.append((start_index, cleaned[start_index:index + 1]))
                start_index = None
    unclosed_start = start_index if brace_count > 0 else None

    if unclosed_start is not None and (outcomes.truncated() if repair is None else repair):
        repaired = _repair_truncated(cleaned[unclosed_start:])
        if repaired is not None:
            outcomes.note_degradation("json_truncation_repaired")
            logger.warning("Repaired a truncated model response; later fields of the object are missing.")
            return repaired

    decoded = []
    covered: list[tuple[int, int]] = []  # spans of whole objects that decoded
    for candidate_start, candidate in candidates:
        try:
            decoded.append(_decode(candidate))
        except (ValueError, json.JSONDecodeError):
            continue
        covered.append((candidate_start, candidate_start + len(candidate)))
    verdicts = [item for item in decoded if _CORE_KEYS & item.keys()]
    if not verdicts:
        # A balanced top-level `{...}` block can still fail to decode when stray text sits
        # *inside* what the brace/quote scanner above treats as a legitimate string -- for
        # example a leading `{"` glitch swallows the real object's own opening brace as
        # two-character "string content", so the whole response is seen as one unparseable
        # candidate instead of garbage-plus-a-complete-object. Recover by trying a strict
        # decode starting at every '{' in the raw text; a complete, well-formed object is no
        # longer lost just because of what precedes or follows it (AUD-10).
        decoder = json.JSONDecoder()
        for index, character in enumerate(cleaned):
            # An object nested in one that decoded is a part of it (one item of a list), never the answer.
            if character != "{" or any(first <= index < last for first, last in covered):
                continue
            try:
                value, _ = decoder.raw_decode(cleaned, index)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and (_CORE_KEYS & value.keys() or _holds_items(value)) and value not in decoded:
                decoded.append(value)
        verdicts = [item for item in decoded if _CORE_KEYS & item.keys()]
    if decoded:
        envelopes = [item for item in decoded if _holds_items(item)]
        # A stray ``{}`` is not the answer.
        return (envelopes or verdicts or [item for item in decoded if item] or decoded)[-1]

    if unclosed_start is not None:
        raise ValueError("Could not find a valid JSON object in response: output ends inside an unclosed object (truncated).")
    if not candidates:
        raise ValueError("No '{' found in response.")
    raise ValueError("Could not find a valid JSON object in response.")
