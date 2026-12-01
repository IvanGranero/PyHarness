"""Content-addressed, reconstructable LLM audit events."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

_WRITE_LOCK = RLock()
# 2.1 adds optional top-level ``pipeline_stage``, ``cost_usd``, ``usage``, ``run_id``, ``arm_id``, ``case_id``; 2.0 records stay readable.
SCHEMA_VERSION = "2.1"
READABLE_SCHEMAS = frozenset({"2.0", "2.1"})


class AuditStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.blobs = self.directory / "blobs"

    def put(self, value: Any) -> str:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        self.blobs.mkdir(parents=True, exist_ok=True)
        target = self.blobs / f"{digest}.json"
        with _WRITE_LOCK:
            if not target.exists():
                temporary = self.blobs / f".{digest}.{uuid4().hex}.tmp"
                try:
                    with temporary.open("xb") as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
        return digest

    def get(self, digest: str) -> Any:
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("Invalid audit blob digest")
        raw = (self.blobs / f"{digest}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Audit blob integrity failure: {digest}")
        return json.loads(raw)

    def append(self, name: str, invocation: dict[str, Any]) -> Path:
        return self.append_event(name, invocation)[0]

    def append_event(self, name: str, invocation: dict[str, Any]) -> tuple[Path, str]:
        """Like ``append`` but also returns the invocation id, so callers can reference the exact record."""
        if not name or name in {".", ".."} or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Audit manifest name must be a filename stem")
        def request_ref(request: dict[str, Any] | None) -> dict[str, Any] | None:
            if request is None:
                return None
            result = dict(request)
            for key in ("messages", "input"):
                if key in result:
                    result[key] = {"message_refs": [self.put(item) for item in result[key]]}
            for key in ("tools", "settings"):
                if key in result:
                    result[key] = {"blob_ref": self.put(result[key])}
            return result

        event = {
            "schema_version": SCHEMA_VERSION, "invocation_id": uuid4().hex,
            **{key: value for key, value in invocation.items() if key not in {
                "messages", "response_text", "response", "settings", "attempts", "tool_actions",
            }},
            "messages": [self.put(message) for message in invocation.get("messages", [])],
            "response_text": self.put(invocation.get("response_text", "")),
            "response": self.put(invocation.get("response")),
            "settings": self.put(invocation.get("settings", {})),
            "tool_actions": self.put(invocation.get("tool_actions", [])),
            "attempts": [
                {
                    **{key: value for key, value in attempt.items() if key not in {"request", "response"}},
                    "request": request_ref(attempt.get("request")),
                    **({"response_ref": self.put(attempt["response"])} if "response" in attempt else {}),
                }
                for attempt in invocation.get("attempts", [])
            ],
        }
        event["event_sha256"] = hashlib.sha256(json.dumps(
            event, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = self.directory / f"{name}.jsonl"
        with _WRITE_LOCK:
            with manifest.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return manifest, event["invocation_id"]

    def replay(self, event: dict[str, Any]) -> dict[str, Any]:
        if event.get("schema_version") not in READABLE_SCHEMAS:
            raise ValueError("Unsupported audit schema")
        if "event_sha256" in event:
            payload = {key: value for key, value in event.items() if key != "event_sha256"}
            digest = hashlib.sha256(json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            if digest != event["event_sha256"]:
                raise ValueError("Audit manifest integrity failure")
        result = dict(event)
        result["messages"] = [self.get(digest) for digest in event["messages"]]
        for key in ("response_text", "response", "settings", "tool_actions"):
            result[key] = self.get(event[key])
        result["attempts"] = []
        for recorded in event["attempts"]:
            attempt = dict(recorded)
            request = dict(attempt["request"]) if attempt.get("request") else None
            if request:
                for key in ("messages", "input"):
                    if key in request:
                        request[key] = [self.get(digest) for digest in request[key]["message_refs"]]
                for key in ("tools", "settings"):
                    if key in request:
                        request[key] = self.get(request[key]["blob_ref"])
            attempt["request"] = request
            if "response_ref" in attempt:
                attempt["response"] = self.get(attempt.pop("response_ref"))
            result["attempts"].append(attempt)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and replay LLM audit manifests without model calls.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args()
    store = AuditStore(arguments.manifest.parent)
    for line in arguments.manifest.read_text(encoding="utf-8").splitlines():
        replayed = store.replay(json.loads(line))
        if arguments.verify_only:
            print(f"Verified {replayed['invocation_id']}: {len(replayed['attempts'])} provider requests")
        else:
            print(json.dumps(replayed, ensure_ascii=False))


if __name__ == "__main__":
    main()