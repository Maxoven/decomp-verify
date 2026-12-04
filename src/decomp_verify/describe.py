"""Step 2 of the pipeline: an LLM writes one short description per bone of the skeleton.

One call per class. The model sees only that class's source code and is told nothing about microservices, the
other classes or the task that follows. This is deliberate: the descriptions are later read by the validator,
and they must not carry the proposer's opinion about where a class belongs.

The set of bones is fixed by the skeleton: descriptions for methods the parser did not find are dropped, and
methods the model skipped stay without a description.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .javasrc import ClassInfo
from .llm import ChatLLM, parse_json

MAX_SOURCE_CHARS = 40_000

DESCRIBE_SYSTEM = (
    "You document Java source code. Describe what the given class does and what each listed method does, in "
    "plain English, using only what the source code shows. State concrete behaviour: what data it holds, "
    "reads or changes and what it calls. Do not mention architecture, layers, modules, services or where the "
    "class should live. Reply with JSON only.")

DESCRIBE_FORMAT = ('{"class": "<one or two sentences>", "methods": {"<method signature exactly as listed>": '
                   '"<one short sentence>"}}')


def describe_class(llm: ChatLLM, cls: ClassInfo, source: str) -> tuple[str, dict[str, str]]:
    listing = "\n".join(f"- {m}" for m in cls.methods) or "(no methods)"
    user = (f"Class: {cls.short}\n\nMethods to describe:\n{listing}\n\nSource code:\n```java\n"
            f"{source[:MAX_SOURCE_CHARS]}\n```\n\nAnswer in this JSON format:\n{DESCRIBE_FORMAT}")
    try:
        reply = parse_json(llm.chat(DESCRIBE_SYSTEM, user, tag=f"describe:{cls.fqcn}"))
    except json.JSONDecodeError:
        return "", {}
    description = " ".join(str(reply.get("class", "")).split())
    raw_methods = reply.get("methods", {}) if isinstance(reply.get("methods"), dict) else {}
    by_name: dict[str, list[str]] = {}
    for signature in cls.methods:
        by_name.setdefault(signature.split("(")[0], []).append(signature)
    methods: dict[str, str] = {}
    for key, text in raw_methods.items():
        key, text = str(key).strip(), " ".join(str(text).split())
        if key in cls.methods:
            methods[key] = text
        else:  # the model shortened the signature: accept it when the method name is unambiguous
            candidates = by_name.get(key.split("(")[0].strip(), [])
            if len(candidates) == 1:
                methods.setdefault(candidates[0], text)
    return description, methods


def describe_app(llm: ChatLLM, classes: Mapping[str, ClassInfo], app_dir: Path,
                 workers: int = 8) -> dict[str, dict]:
    """Descriptions for every class of one application: {fqcn: {"class": str, "methods": {sig: str}}}."""
    from concurrent.futures import ThreadPoolExecutor

    def one(fqcn: str) -> dict:
        cls = classes[fqcn]
        source = (Path(app_dir) / cls.path).read_text(encoding="utf-8", errors="replace")
        description, methods = describe_class(llm, cls, source)
        return {"class": description, "methods": methods}

    names = sorted(classes)  # the calls are independent, so they run in parallel; the output order stays fixed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(names, pool.map(one, names)))


def apply_descriptions(classes: Mapping[str, ClassInfo], descriptions: Mapping[str, dict]) -> None:
    for fqcn, cls in classes.items():
        entry = descriptions.get(fqcn, {})
        cls.description = entry.get("class", "")
        cls.method_descriptions = {m: d for m, d in entry.get("methods", {}).items() if m in cls.methods}


def coverage(classes: Mapping[str, ClassInfo]) -> dict[str, float]:
    n_methods = sum(len(c.methods) for c in classes.values())
    described = sum(1 for c in classes.values() for m in c.methods if c.method_descriptions.get(m))
    return {"classes": len(classes), "classes_described": sum(1 for c in classes.values() if c.description),
            "methods": n_methods, "methods_described": described}
