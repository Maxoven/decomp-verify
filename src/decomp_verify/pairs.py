"""Labelled tasks built from the reference decompositions, for measuring a validator on its own, without any
proposer in the loop (the pilot).

``reference_pairs``   yes/no task. For every class with a known answer: one positive pair per service it
                      belongs to, one negative pair per other reference service.
``reference_choices`` choice task. For every class with a known answer: pick one of the reference services.

The reference gives service names but no descriptions. With ``members=True`` a service is characterised by the
other classes it contains; the class under review is never listed (that would leak the label).
"""
from __future__ import annotations

from typing import Mapping

from .javasrc import ClassInfo
from .reference import Reference
from .verifiers import VerifyItem


def reference_pairs(ref: Reference, classes: Mapping[str, ClassInfo],
                    members: bool = True) -> list[tuple[VerifyItem, int]]:
    clusters = ref.clusters(include_uncounted=False)
    pairs = []
    for fqcn in ref.scored_classes:
        for service in ref.services:
            listed = [classes[c].short for c in sorted(clusters[service]) if c != fqcn] if members else []
            item = VerifyItem(app=ref.app, cls=classes[fqcn], service=service, members=listed,
                              other_services=[s for s in ref.services if s != service])
            pairs.append((item, int(service in ref.allowed[fqcn])))
    return pairs


def reference_choices(ref: Reference, classes: Mapping[str, ClassInfo],
                      members: bool = True) -> list[tuple[ClassInfo, dict[str, str], frozenset[str]]]:
    """(class, {service: text describing it}, set of correct services) for every class with a known answer."""
    clusters = ref.clusters(include_uncounted=False)
    tasks = []
    for fqcn in ref.scored_classes:
        services = {}
        for service in ref.services:
            listed = [classes[c].short for c in sorted(clusters[service]) if c != fqcn]
            services[service] = (f'The microservice "{service}", which contains the classes: '
                                 + ", ".join(listed)) if members and listed else f'The microservice "{service}".'
        tasks.append((classes[fqcn], services, ref.allowed[fqcn]))
    return tasks
