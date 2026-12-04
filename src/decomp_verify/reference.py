"""Reference (ground-truth) decompositions from Wang, Bornais & Rubin (ASE 2024).

Two properties of the published reference matter for every metric:

* A class can belong to several services (marked ``duplicate`` in the CSV), e.g. ``BaseEntity`` in PetClinic
  is copied into customers, vets and visits. ``Reference.allowed`` therefore maps a class to a *set*.
* Some classes are ``uncounted`` ("not in microservice"): the reference microservice version dropped them.
  They stay in the class universe (the proposer still has to place them) but have no correct answer.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import DATA_DIR

UNCOUNTED = "uncounted"

# Typos in the study's classes.txt, checked against the source at the pinned commit
# (src/Backend/OrderService/src/main/java/smpl/ordering/...). The reference CSV has the right names.
CLASSES_TXT_FIXES = {
    "smpl.ordSring.OrderingInitializer": "smpl.ordering.OrderingInitializer",
    "smpl.ordering.repositories.mongodb.models.CatalogItem1": "smpl.ordering.repositories.mongodb.models.CatalogItem",
}


@dataclass(frozen=True)
class Reference:
    app: str
    classes: tuple[str, ...]  # class universe of the monolith (fully qualified names)
    allowed: dict[str, frozenset[str]] = field(hash=False)  # class -> services it belongs to (empty if uncounted)

    @property
    def services(self) -> tuple[str, ...]:
        return tuple(sorted({s for ss in self.allowed.values() for s in ss}))

    @property
    def scored_classes(self) -> tuple[str, ...]:
        """Classes that have at least one correct service."""
        return tuple(c for c in self.classes if self.allowed.get(c))

    @property
    def unique_classes(self) -> tuple[str, ...]:
        """Classes with exactly one correct service."""
        return tuple(c for c in self.classes if len(self.allowed.get(c, ())) == 1)

    def clusters(self, include_uncounted: bool = True) -> dict[str, set[str]]:
        """Service -> classes, with duplicated classes listed in every service they belong to (as in the
        study's ``ground_truth.rsf``)."""
        out: dict[str, set[str]] = {s: set() for s in self.services}
        for c in self.classes:
            ss = self.allowed.get(c, frozenset())
            if not ss and include_uncounted:
                out.setdefault(UNCOUNTED, set()).add(c)
            for s in ss:
                out[s].add(c)
        return out


def load_reference(app: str, data_dir: Path = DATA_DIR) -> Reference:
    allowed: dict[str, set[str]] = {}
    microagent = data_dir / "reference_microagent" / f"{app}.json"
    if microagent.exists():
        # MicroAgent artifact format: {service: [classes]}, a class may be listed under several services and
        # under "uncounted". The class universe is the set of classes named in the file.
        for service, names in json.loads(microagent.read_text(encoding="utf-8")).items():
            for name in names:
                allowed.setdefault(name, set())
                if service != UNCOUNTED:
                    allowed[name].add(service)
        return Reference(app=app, classes=tuple(sorted(allowed)),
                         allowed={c: frozenset(s) for c, s in allowed.items()})
    with open(data_dir / "reference" / f"{app}_classes.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["class full name"].strip()
            service = row["reference decomposition"].strip()
            allowed.setdefault(name, set())
            if service != UNCOUNTED:
                allowed[name].add(service)

    universe_file = data_dir / "ase2024" / app / "classes.txt"
    universe = [ln.strip() for ln in universe_file.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    universe = [CLASSES_TXT_FIXES.get(c, c) for c in universe]
    missing = sorted(set(allowed) - set(universe))
    extra = sorted(set(universe) - set(allowed))
    if missing or extra:
        raise ValueError(f"{app}: reference and class universe disagree; only in reference: {missing}; "
                         f"only in classes.txt: {extra}")
    return Reference(app=app, classes=tuple(sorted(universe)),
                     allowed={c: frozenset(s) for c, s in allowed.items()})
