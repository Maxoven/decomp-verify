"""End-to-end pipeline tests with a scripted LLM and an oracle validator (no network, no GPU)."""
import json
from pathlib import Path
from types import SimpleNamespace

from decomp_verify.cli import SUMMARY_DIR
from decomp_verify.describe import apply_descriptions, coverage, describe_class
from decomp_verify.javasrc import load_classes
from decomp_verify.pairs import reference_choices, reference_pairs
from decomp_verify.pipeline import PipelineConfig, run_pipeline
from decomp_verify.proposer import Proposer
from decomp_verify.reference import load_reference
from decomp_verify.verifiers import FunctionVerifier, RandomVerifier, build_list_state, build_state

APP = "jpetstore"
WRONG = {  # three deliberately misplaced classes: class -> wrong service
    "org.mybatis.jpetstore.domain.Order": "catalog",
    "org.mybatis.jpetstore.mapper.AccountMapper": "order",
    "org.mybatis.jpetstore.domain.Product": "account",
}
BAD_LIST = {"everything": "The whole application."}


class ScriptedLLM:
    """First proposes a one-service list, then (given feedback) the reference services. Assigns the reference
    with three errors; on repair, moves every doubted class to its right service."""

    def __init__(self, ref, bad_first_list=False):
        self.ref, self.bad_first_list = ref, bad_first_list
        self.cfg = SimpleNamespace(model="scripted")
        self.tags, self.prompts = [], []

    def chat(self, system, user, tag=""):
        self.tags.append(tag)
        self.prompts.append(user)
        truth = {c: sorted(self.ref.allowed[c])[0] for c in self.ref.classes}
        if tag == "services":
            if self.bad_first_list and "Your previous proposal" not in user:
                services = BAD_LIST
            else:
                services = {s: f"Handles {s}." for s in self.ref.services}
            return json.dumps({"services": [{"name": n, "description": d} for n, d in services.items()]})
        if tag == "assign":
            if '"everything"' in user:
                return json.dumps({"assignments": {c: "everything" for c in truth}})
            return json.dumps({"assignments": {c: WRONG.get(c, s) for c, s in truth.items()}})
        if tag == "repair":
            doubted = [c for c in truth if f"[{c}]" in user]
            return "```json\n" + json.dumps({"assignments": {c: truth[c] for c in doubted}}) + "\n```"
        raise AssertionError(tag)

    def usage(self):
        return {"calls": len(self.tags)}


def _setup(**kwargs):
    ref = load_reference(APP)
    classes = load_classes(SUMMARY_DIR / f"{APP}.json")
    return ref, classes, ScriptedLLM(ref, **kwargs)


def _oracle(ref):
    def rank(cls, services):
        hit = [s for s in services if s in ref.allowed[cls.fqcn]]
        return {s: (0.9 / len(hit) if s in hit else 0.1 / max(len(services) - len(hit), 1)) if hit
                else 1.0 / len(services) for s in services}

    return FunctionVerifier(
        score_fn=lambda item: 0.95 if item.service in ref.allowed[item.cls.fqcn] else 0.05,
        rank_fn=rank,
        list_fn=lambda services: 0.9 if set(services) == set(ref.services) else 0.1,
        name="oracle")


def test_no_verifier_proposes_once_and_keeps_the_assignment():
    ref, classes, llm = _setup()
    result = run_pipeline(APP, classes, Proposer(llm), None, PipelineConfig(), ref)
    assert llm.tags == ["services", "assign"]
    assert result["service_list_attempts"] == []
    assert result["metrics_final"] == result["metrics_initial"]
    assert result["metrics_initial"]["assignment_accuracy"] < 1.0


def test_oracle_validator_repairs_all_errors(tmp_path):
    ref, classes, llm = _setup()
    result = run_pipeline(APP, classes, Proposer(llm), _oracle(ref), PipelineConfig(max_rounds=2), ref, tmp_path)
    assert len(result["service_list_attempts"]) == 1  # the first list is accepted
    assert result["history"][0]["rejected"] == 3 and result["history"][0]["moved"] == 3
    assert result["history"][1] == {"round": 2, "checked": 3, "rejected": 0, "moved": 0, "moves": {}}
    assert result["metrics_final"]["assignment_accuracy"] == 1.0
    assert result["metrics_final"]["mojofm"] > result["metrics_initial"]["mojofm"]
    assert (tmp_path / "result.json").exists() and (tmp_path / "service_list_attempts.json").exists()
    assert len((tmp_path / "decisions.jsonl").read_text().splitlines()) == len(ref.classes) + 3


def test_rejected_service_list_is_proposed_again_with_feedback():
    ref, classes, llm = _setup(bad_first_list=True)
    result = run_pipeline(APP, classes, Proposer(llm), _oracle(ref), PipelineConfig(), ref)
    attempts = result["service_list_attempts"]
    assert [a["p_list"] for a in attempts] == [0.1, 0.9]
    assert list(attempts[0]["services"]) == ["everything"] and len(attempts[0]["weakest_classes"]) == 8
    assert llm.tags[:3] == ["services", "services", "assign"]
    assert "rated the probability that this list is suitable at 0.10" in llm.prompts[1]
    assert {s["name"] for s in result["final"]["services"]} == set(ref.services)


def test_best_list_is_kept_when_none_passes():
    ref, classes, llm = _setup()
    always_low = FunctionVerifier(lambda item: 0.9, list_fn=lambda services: 0.2)
    result = run_pipeline(APP, classes, Proposer(llm), always_low, PipelineConfig(list_max_attempts=2), ref)
    assert len(result["service_list_attempts"]) == 2
    assert {s["name"] for s in result["final"]["services"]} == set(ref.services)


def test_random_validator_runs():
    ref, classes, llm = _setup()
    result = run_pipeline(APP, classes, Proposer(llm), RandomVerifier(0.3, seed=1), PipelineConfig(), ref)
    assert result["verifier"] == "random:0.3"
    assert result["history"][0]["checked"] == len(ref.classes)


def test_pilot_tasks_do_not_leak_the_class_into_the_member_list():
    ref, classes, _ = _setup()
    pairs = reference_pairs(ref, classes)
    assert len(pairs) == len(ref.scored_classes) * len(ref.services)
    for item, _label in pairs:
        assert item.cls.short not in item.members
        assert f'Candidate microservice: "{item.service}"' in build_state(item, "members")
    assert all(not item.members for item, _ in reference_pairs(ref, classes, members=False))
    for cls, services, correct in reference_choices(ref, classes):
        assert correct <= set(services)
        assert all(f" {cls.short}," not in text and not text.endswith(f" {cls.short}") for text in services.values())


def test_describe_keeps_only_bones_of_the_skeleton():
    _, classes, _ = _setup()
    cls = classes["org.mybatis.jpetstore.service.OrderService"]
    reply = {"class": "Creates and loads orders.",
             "methods": {"getOrder(int): Order": "Loads one order with its line items.",
                         "insertOrder": "Stores an order and updates stock.",  # shortened signature
                         "inventedMethod(): void": "Does not exist."}}
    llm = SimpleNamespace(chat=lambda system, user, tag="": json.dumps(reply))
    description, methods = describe_class(llm, cls, "class OrderService {}")
    assert description == "Creates and loads orders."
    assert methods == {"getOrder(int): Order": "Loads one order with its line items.",
                       "insertOrder(Order): void": "Stores an order and updates stock."}

    apply_descriptions(classes, {cls.fqcn: {"class": description, "methods": methods}})
    text = cls.summary()
    assert "Purpose: Creates and loads orders." in text
    assert "- getOrder(int): Order - Loads one order with its line items." in text
    assert coverage(classes)["classes_described"] == 1


def test_describe_prompt_does_not_mention_services():
    from decomp_verify.describe import DESCRIBE_SYSTEM

    _, classes, _ = _setup()
    seen = {}

    def chat(system, user, tag=""):
        seen["user"] = user
        return "{}"

    describe_class(SimpleNamespace(chat=chat), classes["org.mybatis.jpetstore.domain.Order"], "class Order {}")
    assert "microservice" not in seen["user"].lower()
    assert "do not mention" in DESCRIBE_SYSTEM.lower()


def test_list_state_fits_the_budget_for_every_app():
    for app in ("jpetstore", "spring-petclinic", "partsunlimited", "demo"):
        ref = load_reference(app)
        classes = load_classes(SUMMARY_DIR / f"{app}.json")
        state = build_list_state(app, classes, {s: f"Handles {s}." for s in ref.services})
        assert len(state) <= 9000
        assert all(f"- {c.short}:" in state for c in classes.values())


def test_validator_moves_rejected_classes_itself(tmp_path):
    """repair="validator": the proposer is never asked to repair; the validator's ranking decides the move."""
    ref, classes, llm = _setup()
    result = run_pipeline(APP, classes, Proposer(llm), _oracle(ref),
                          PipelineConfig(max_rounds=2, repair="validator"), ref, tmp_path)
    assert "repair" not in llm.tags
    assert result["history"][0]["moved"] == result["history"][0]["rejected"] > 0
    assert result["metrics_final"]["assignment_accuracy"] == 1.0


def test_injected_errors_are_found_and_fixed_by_an_oracle(tmp_path):
    ref, classes, llm = _setup()
    fixed = {name: f"The {name} microservice." for name in ref.services}
    result = run_pipeline(APP, classes, Proposer(llm), _oracle(ref), PipelineConfig(repair="validator"), ref,
                          tmp_path, fixed_services=fixed, inject_rate=0.3, inject_seed=1)
    assert len(result["injected"]) == round(0.3 * len(ref.scored_classes))
    assert result["metrics_initial"]["assignment_accuracy"] < 0.7
    assert result["metrics_final"]["assignment_accuracy"] == 1.0


def test_reasoning_rows():
    """What LogitVerifier makes of a generated reasoning row before it reads the answer."""
    from decomp_verify.verifiers import LogitVerifier

    CLOSE, PAD, NEWLINE, WORD = 2, 0, 3, 4
    v = object.__new__(LogitVerifier)
    v._think_close, v._specials = CLOSE, {CLOSE, PAD}
    v._tail_closed, v._tail_forced = [CLOSE, NEWLINE, NEWLINE], [NEWLINE, CLOSE, NEWLINE, NEWLINE]
    # the model closed its thinking block; the rest of the row is padding
    full, detail = v._finish_row([9, 9], [WORD, WORD, NEWLINE, CLOSE, PAD, PAD])
    assert full == [9, 9, WORD, WORD, NEWLINE, CLOSE, NEWLINE, NEWLINE]
    assert detail == {"new_tokens": 4, "forced_close": False}
    # the token budget ran out: the block is closed for the model
    full, detail = v._finish_row([9], [WORD, WORD, WORD])
    assert full == [9, WORD, WORD, WORD, NEWLINE, CLOSE, NEWLINE, NEWLINE]
    assert detail == {"new_tokens": 3, "forced_close": True}
    # the model ended its turn without closing the block
    full, detail = v._finish_row([9], [WORD, PAD, PAD])
    assert full == [9, WORD, NEWLINE, CLOSE, NEWLINE, NEWLINE] and detail["forced_close"]


def test_training_set_from_mined_projects(tmp_path):
    """build() turns mined project files into pairs; the choice rows use one of three option wordings."""
    from dataclasses import asdict

    from decomp_verify.javasrc import ClassInfo
    from decomp_verify.traindata import (ENTAILMENT, RANK_WORDINGS, Summaries, build, load_pairs, looks_like_system,
                                         nli_examples, option_text)

    classes, owner = {}, {}
    for service, names in {"order-service": ["Order", "OrderLine", "OrderController", "Invoice"],
                           "user-service": ["User", "UserController", "Profile", "Address"]}.items():
        for name in names:
            fqcn = f"shop.{service.split('-')[0]}.{name}"
            classes[fqcn] = ClassInfo(fqcn=fqcn, kind="class", path=f"{service}/{name}.java", annotations=[],
                                      extends=[], implements=[], constants=[], fields=["Long id"],
                                      methods=["getId(): Long"], uses=[], tables=[], doc="")
            owner[fqcn] = service
    (tmp_path / "mined").mkdir()
    (tmp_path / "mined" / "someone__shop.json").write_text(json.dumps(
        {"repo": "someone/shop", "commit": "abc", "source": "github-search",
         "stats": {"project": "someone__shop", "services": 2, "classes": 8, "duplicated": 0}, "owner": owner,
         "classes": {k: asdict(v) for k, v in classes.items()}}), encoding="utf-8")
    summary = build(None, tmp_path)
    assert summary["projects_used"] == 1 and summary["projects_by_source"] == {"github-search": 1}
    pairs = load_pairs(tmp_path / "pairs.jsonl")
    assert len(pairs) == 16 and sum(p["label"] for p in pairs) == 8  # every class: its own and the other service
    positive = next(p for p in pairs if p["label"])
    assert positive["fqcn"].rsplit(".", 1)[-1] not in positive["members"]  # the class itself is not listed

    summaries = Summaries(tmp_path / "summaries")
    rows = nli_examples(pairs, summaries, rank_wording="mixed")
    assert len(rows) == 3 * len(pairs)
    assert sum(label == ENTAILMENT for _, label in rows) == len(pairs) + 8
    choice_rows = [text for text, _ in rows[2::3]]
    assert any("which contains the classes:" in t for t in choice_rows)
    assert any(t.endswith("microservice.") for t in choice_rows)
    assert {option_text("a", ["B"], w) for w in RANK_WORDINGS} == {
        "a", "The a microservice.", 'The microservice "a", which contains the classes: B'}
    assert looks_like_system(["gateway", "orders", "users"], ["orders", "users"])
    assert looks_like_system(["a", "b"], ["order-service", "user-svc"])
    assert not looks_like_system(["word-count", "jdbc-demo"], ["word-count", "kafka-beginner"])


def test_assign_places_classes_and_repairs():
    """decomp-verify assign: first placement by the choice question, then review rounds that move a class."""
    from decomp_verify.assign import assign, classes_from_source

    ref, classes, _ = _setup()
    truth = {c: sorted(ref.allowed[c])[0] for c in ref.scored_classes}
    classes = {c: classes[c] for c in truth}
    wrong_first = sorted(truth)[0]

    def rank(cls, services):
        if "which contains the classes" not in next(iter(services.values())) and cls.fqcn == wrong_first:
            target = next(s for s in services if s != truth[cls.fqcn])  # a mistake in the first placement
        else:
            target = truth[cls.fqcn]
        return {s: 0.9 if s == target else 0.1 / (len(services) - 1) for s in services}

    verifier = FunctionVerifier(score_fn=lambda item: 0.95 if item.service == truth[item.cls.fqcn] else 0.05,
                                rank_fn=rank)
    result = assign(APP, classes, {s: "" for s in ref.services}, verifier)
    assert result["assignment"] == truth
    assert result["history"][0]["moved"][0]["class"] == wrong_first and not result["doubtful"]
    # seed classes stay where they are given
    seeded = assign(APP, classes, {s: {"classes": [wrong_first]} if s != truth[wrong_first] and i == 0 else ""
                                   for i, s in enumerate(sorted(ref.services, key=lambda s: s == truth[wrong_first]))},
                    verifier)
    assert seeded["assignment"][wrong_first] != truth[wrong_first]
    assert classes_from_source(Path(__file__).parent) == {}
