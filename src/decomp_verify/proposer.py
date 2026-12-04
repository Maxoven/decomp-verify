"""The proposing LLM. Three separate jobs:

* ``propose_services`` - step 3: which microservices should exist (names and responsibilities only)
* ``assign``           - step 4: put every class into one of those microservices
* ``repair``           - step 4: reconsider assignments the validator rejected
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .javasrc import ClassInfo
from .llm import ChatLLM, parse_json


@dataclass
class Decomposition:
    services: dict[str, str] = field(default_factory=dict)  # service name -> description
    assignment: dict[str, str] = field(default_factory=dict)  # class (fqcn) -> service name

    def members(self, service: str) -> list[str]:
        return sorted(c for c, s in self.assignment.items() if s == service)

    def to_json(self) -> dict:
        return {"services": [{"name": n, "description": d, "classes": self.members(n)}
                             for n, d in self.services.items()]}

    def copy(self) -> "Decomposition":
        return Decomposition(dict(self.services), dict(self.assignment))


SYSTEM = (
    "You are a software architect migrating a monolithic Java application to microservices. "
    "Group classes by business capability, keep classes that change together and share data in the same "
    "microservice, and minimise calls between microservices. Reply with JSON only.")

SERVICES_FORMAT = ('{"services": [{"name": "<short lowercase name>", "description": "<one or two sentences: '
                   'what this microservice is responsible for>"}]}')
ASSIGN_FORMAT = '{"assignments": {"<fully qualified class name>": "<microservice name>"}}'


def _class_block(classes: Mapping[str, ClassInfo], names: Sequence[str]) -> str:
    return "\n\n".join(f"[{n}]\n{classes[n].summary()}" for n in names)


def _service_list(services: Mapping[str, str]) -> str:
    return "\n".join(f'- "{name}": {description}' for name, description in services.items())


def _resolve_name(name: str, universe: Mapping[str, ClassInfo]) -> str | None:
    if name in universe:
        return name
    short = name.rsplit(".", 1)[-1]
    hits = [c for c in universe if c.rsplit(".", 1)[-1] == short]
    return hits[0] if len(hits) == 1 else None


class Proposer:
    def __init__(self, llm: ChatLLM, n_services: int | None = None):
        self.llm, self.n_services = llm, n_services

    # ------------------------------------------------------------------------------- step 3: service list
    def propose_services(self, app: str, classes: Mapping[str, ClassInfo],
                         feedback: str | None = None) -> dict[str, str]:
        names = sorted(classes)
        count = (f"Use exactly {self.n_services} microservices." if self.n_services
                 else "Choose the number of microservices yourself.")
        user = (f"Application: {app}\n\nClasses of the monolith ({len(names)}):\n\n"
                f"{_class_block(classes, names)}\n\nDecide which microservices this application should be "
                f"split into. Do not assign classes yet. {count}")
        if feedback:
            user += f"\n\n{feedback}"
        user += f"\n\nAnswer in this JSON format:\n{SERVICES_FORMAT}"
        try:
            listed = parse_json(self.llm.chat(SYSTEM, user, tag="services")).get("services", [])
        except (json.JSONDecodeError, AttributeError):
            return {}
        services: dict[str, str] = {}
        for entry in listed:
            if isinstance(entry, dict) and str(entry.get("name", "")).strip():
                services.setdefault(str(entry["name"]).strip(), " ".join(str(entry.get("description", "")).split()))
        return services

    # ------------------------------------------------------------------------------- step 4: assignment
    def assign(self, app: str, classes: Mapping[str, ClassInfo], services: Mapping[str, str]) -> Decomposition:
        decomposition = Decomposition(services=dict(services))
        remaining = sorted(classes)
        for attempt in range(2):  # one follow-up for classes the model forgot
            if not remaining or not services:
                break
            user = (f"Application: {app}\n\nMicroservices:\n{_service_list(services)}\n\n"
                    f"Classes to assign ({len(remaining)}):\n\n{_class_block(classes, remaining)}\n\n"
                    "Assign every class to exactly one of the microservices above.\n\n"
                    f"Answer in this JSON format:\n{ASSIGN_FORMAT}")
            self._apply(decomposition, self.llm.chat(SYSTEM, user, tag="assign" if attempt == 0 else
                                                     "assign-missing"), classes, only=set(remaining))
            remaining = [n for n in remaining if n not in decomposition.assignment]
        return decomposition

    def propose(self, app: str, classes: Mapping[str, ClassInfo]) -> Decomposition:
        """Steps 3 and 4 without any validator."""
        return self.assign(app, classes, self.propose_services(app, classes))

    def _apply(self, decomposition: Decomposition, reply: str, classes: Mapping[str, ClassInfo],
               only: set[str]) -> dict[str, str]:
        """Apply {"assignments": {class: service}}; ignores unknown classes and unknown services."""
        applied: dict[str, str] = {}
        try:
            assignments = parse_json(reply).get("assignments", {})
        except (json.JSONDecodeError, AttributeError):
            return applied
        if not isinstance(assignments, dict):
            return applied
        for raw, service in assignments.items():
            fqcn = _resolve_name(str(raw).strip(), classes)
            service = str(service).strip()
            if fqcn in only and service in decomposition.services:
                decomposition.assignment[fqcn] = service
                applied[fqcn] = service
        return applied

    @staticmethod
    def _service_block(decomposition: Decomposition, classes: Mapping[str, ClassInfo]) -> str:
        lines = []
        for name, description in decomposition.services.items():
            members = ", ".join(classes[c].short for c in decomposition.members(name)) or "(empty)"
            lines.append(f'- "{name}": {description}\n  Classes: {members}')
        return "\n".join(lines)

    # ------------------------------------------------------------------------------- step 4: repair
    def repair(self, app: str, classes: Mapping[str, ClassInfo], decomposition: Decomposition,
               rejected: Mapping[str, float]) -> dict[str, str]:
        """Ask the proposer to reconsider rejected assignments. ``rejected`` maps class -> validator P(yes).
        Returns class -> service after reconsideration (it may keep the old service)."""
        if not rejected:
            return {}
        blocks = []
        for fqcn in sorted(rejected):
            blocks.append(f"[{fqcn}]\nCurrently in: \"{decomposition.assignment[fqcn]}\" "
                          f"(reviewer confidence that this is right: {rejected[fqcn]:.2f})\n"
                          f"{classes[fqcn].summary()}")
        user = (f"Application: {app}\n\nCurrent microservices:\n{self._service_block(decomposition, classes)}\n\n"
                "A reviewer doubts the placement of the classes below. Reconsider each one: move it to the "
                "microservice where it fits best, or keep it where it is if the current placement is right.\n\n"
                + "\n\n".join(blocks) + f"\n\nAnswer in this JSON format:\n{ASSIGN_FORMAT}")
        return self._apply(decomposition, self.llm.chat(SYSTEM, user, tag="repair"), classes,
                           only=set(rejected))
