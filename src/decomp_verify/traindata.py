"""Labelled (class, service) pairs for fine-tuning a validator, mined from open-source microservice projects.

Recipe (after MonoEmbed, Sellami & Saied 2025): in a multi-module Java project every module with its own
``src/main/java`` is one microservice, and a class belongs to the microservice whose module contains it.

    positive pair   class + its own service                      label 1
    negative pair   class + another service of the same project  label 0

What is filtered out, and why:
  * shared modules (common, core, api, util, ...): libraries, not services
  * services with fewer than ``MIN_CLASSES`` classes, projects with fewer than two services left
  * classes whose fully qualified name occurs in several services (copies; no single right answer)
  * any project that contains code of the ten evaluation applications (would leak the test set)
  * projects where build modules clearly are not microservices: more than ``MAX_MODULE_RATIO`` modules per
    microservice counted by the dataset authors (e.g. 76 modules for 8 services)
  * repositories that hold several applications (the same module name occurs twice) and hand-excluded
    collections of examples
  * classes with no members (only a name) and boilerplate copied into two or more services
  * a negative pair is skipped when the other service has a class of the same name (boilerplate copies)
  * large projects are capped at ``MAX_TARGETS`` target classes so that a few of them do not dominate
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict
from pathlib import Path

from .javasrc import ClassInfo, _resolve, parse_file

MIN_CLASSES = 3
MAX_TARGETS = 400  # target classes per project
MAX_NEGATIVES = 3  # negative pairs per class
MAX_MEMBERS = 40  # other classes of the service shown to the validator
GENERIC_SERVICE_NAMES = {"java", "jvm", "services", "service", "src", "main", "app"}  # say nothing about the service
# Projects excluded after reading their module lists: the modules are not microservices of one application.
EXCLUDED_PROJECTS = {
    "akka__alpakka": "connector library; modules are independent connectors",
    "confluentinc__examples": "collection of unrelated examples",
    "lightstep__opentelemetry-examples": "collection of unrelated examples",
    "erdemdmr__microprofile-samples": "collection of unrelated samples",
    "virtualcell__vcell": "desktop/scientific application; modules are libraries and tools (cli, math, imagej)",
    "behaviosec__explore-flink": "one application plus a data generator",
    "GeoKnow__LinkedGeoData": "two command-line tools",
    "tmtsoftware__csw": "framework; JVM modules of libraries",
    "geoserver__geoserver-cloud": "most modules are starters and libraries (autoconfigure, geotools, jdbcconfig)",
}
VALIDATION_SHARE = 0.15  # of the projects, chosen by hash of the project name
MAX_MODULE_RATIO = 2.0  # drop a project with more than this many modules per microservice counted by the dataset authors

SHARED_NAMES = {"common", "commons", "core", "shared", "api", "util", "utils", "lib", "libs", "library", "model",
                "models", "client", "clients", "sdk", "starter", "parent", "base", "contract", "contracts", "domain",
                "dto", "proto", "protocol", "test", "tests", "testing", "example", "examples", "sample", "samples",
                "demo", "docs", "tools", "tool", "build", "bom", "integration", "it", "e2e", "benchmark",
                "benchmarks", "buildsrc", "support", "infrastructure", "infra", "framework", "plugin", "plugins"}
SHARED_SUFFIX = re.compile(r"[-_.](common|commons|core|shared|api|client|model|models|util|utils|test|tests|"
                           r"starter|sdk|lib|dto|contract|contracts|proto|support|testing|it)$")
SKIP_PATH = re.compile(r"/(node_modules|target|build|out|generated|generated-sources|\.gradle|test|tests|"
                       r"examples?|samples?|docs?|benchmarks?|archetype[^/]*)/")

# Packages of the ten evaluation applications and of their well-known upstream variants.
EVAL_PACKAGES = ("org.mybatis.jpetstore", "org.springframework.samples.petclinic", "smpl.ordering",
                 "com.coveros.training", "com.acmeair", "com.passjava", "com.jackson0714.passjava", "com.central",
                 "com.goodskill", "org.seckill", "com.youlai", "io.gulimall", "com.atguigu.gulimall",
                 "com.microsoft.partsunlimited")
EVAL_REPO_WORDS = ("petclinic", "jpetstore", "partsunlimited", "acmeair", "passjava", "goodskill", "youlai",
                   "gulimall", "microservices-platform", "7ep",
                   "train-ticket")  # Train Ticket is kept out as a later, larger test case


# A module with one of these is a deployable service, not a library (used for projects found on GitHub, for
# which nobody has counted the microservices).
ENTRY_ANNOTATIONS = {"@SpringBootApplication", "@SpringCloudApplication", "@EnableAutoConfiguration", "@QuarkusMain",
                     "@EnableEurekaServer", "@EnableConfigServer", "@EnableZuulProxy", "@EnableDiscoveryClient"}
MAX_SERVICES = 40  # GitHub projects with more service modules than this are frameworks or collections
# Words in a module name that mark a demonstration or a code generator, not a service of the system.
DEMO_TOKENS = {"demo", "demos", "sample", "samples", "example", "examples", "tutorial", "tutorials", "quickstart",
               "learn", "study", "generator", "mbg", "codegen", "benchmark", "playground", "simple", "hello",
               "helloworld", "archetype", "template", "test", "tests"}
# Words in a repository name that mark a collection of unrelated programs.
COLLECTION_NAME = re.compile(r"(samples|examples|tutorials?|learning|learn|study|reading|lessons?|course|udemy|"
                             r"laborator|guides?|playground|practi[cs]e|interview|leetcode|awesome|notes|"
                             r"anydemo|boot-demo|in-action|bytes|framework|starter|sdk)", re.I)
# Module names that show that the modules form one distributed system.
INFRASTRUCTURE = re.compile(r"(gateway|zuul|eureka|registry|discovery|config-?server|configserver|nacos|oauth|"
                            r"auth|uaa|sso)", re.I)
SERVICE_NAME = re.compile(r"((service|svc|server|provider|consumer|manager|ms)[-_]?\d*$|^(service|svc|ms)[-_])", re.I)
# GitHub repositories excluded after reading their module lists.
EXCLUDED_GITHUB = {
    "alibaba__Sentinel": "library with a dashboard and demonstration modules",
    "alibaba__spring-cloud-alibaba": "library; the modules are independent examples",
    "acloudyh__springCloud": "tutorial; the same service copied under several port numbers",
    "jolie__jolie": "language tooling",
    "spring-cloud__spring-cloud-task": "library; the modules are samples",
    "officefloor__OfficeFloor": "framework; the modules are independent tutorials",
    "IBMStreams__streamsx.health": "toolkits of a streaming platform, not services of one application",
    "SeldonIO__seldon-server": "platform components and import tools",
    "vostok__hercules": "one data pipeline whose modules are interchangeable sinks and adapters",
    "Activiti__activiti-cloud": "framework; the modules are starters",
    "activej__activej": "framework",
    "apache__dubbo": "framework",
    "apache__incubator-seata": "framework; the modules are its servers",
    "citrusframework__citrus": "test framework",
    "devicehive__devicehive-java-server": "the modules found are data-access layers",
    "dromara__raincat": "transaction framework",
    "eldermoraes__javaee8-cookbook": "book chapters",
    "gudaoxuri__dew": "framework",
    "hellosatish__microservice-patterns": "collection of unrelated examples",
    "in28minutes__spring-microservices": "course material; the modules are separate exercises",
    "javahongxi__whatsmars": "collection of unrelated samples",
    "ldcsaa__hp-soa": "framework",
    "livelessons-spring__building-microservices": "course material; the modules are separate lessons",
    "mahedee__articles": "code for separate articles",
    "micronaut-projects__micronaut-core": "framework",
    "PacktPublishing__Spring-Microservices": "book chapters",
    "shuzheng__zheng": "the modules are layers (dao, rpc, web) of each domain, not services",
    "smallnest__rpcx-java": "library with a demo client and server",
    "spring-avengers__dts": "transaction framework",
    "spring-cloud__spring-cloud-kubernetes": "library",
    "wso2__product-integrator-mi": "product runtime; the modules are components",
    "wso2__product-microgateway": "product runtime; the modules are components",
    "xiancloud__xian": "framework",
    "zhihuili__flower": "framework",
}


def is_demo(module_name: str) -> bool:
    return bool(set(re.split(r"[-_.]", module_name.lower())) & DEMO_TOKENS)


def looks_like_system(module_names: list[str], services: list[str]) -> bool:
    """One distributed system rather than a set of unrelated programs: it has an infrastructure module
    (gateway, registry, authentication, ...) or at least half of its services are named as services."""
    if any(INFRASTRUCTURE.search(name) for name in module_names):
        return True
    return sum(bool(SERVICE_NAME.search(name)) for name in services) * 2 >= len(services) > 0


def has_entry_point(declaration: dict) -> bool:
    return (bool(ENTRY_ANNOTATIONS & set(declaration["annotations"]))
            or any(m.startswith("main(String[]") for m in declaration["methods"]))


def is_shared(module_name: str) -> bool:
    name = module_name.lower()
    tokens = set(re.split(r"[-_.]", name))
    camel = re.search(r"(Core|Client|Common|Data|Api|Utils?|Models?)$", module_name)  # e.g. BaragonCore
    return (name in SHARED_NAMES or bool(SHARED_SUFFIX.search(name)) or bool(tokens & {"common", "commons", "core"})
            or (camel is not None and camel.start() > 0))


def find_services(project_dir: Path) -> dict[str, Path]:
    """Module name -> its ``src/main/java`` directory, shared modules excluded."""
    services: dict[str, Path] = {}
    for java_root in sorted(project_dir.rglob("src/main/java")):
        rel = "/" + java_root.relative_to(project_dir).as_posix() + "/"
        if not java_root.is_dir() or SKIP_PATH.search(rel.replace("/src/main/java/", "/")):
            continue
        module = java_root.parent.parent.parent
        if module == project_dir:  # single-module build: not a service of its own
            continue
        name = module.name
        if is_shared(name):
            continue
        if len(name) <= 2 or name.lower() in GENERIC_SERVICE_NAMES:
            continue
        if name in services:  # the same module name twice: several applications live in this repository
            return {}
        services[name] = java_root
    return services


def mine_project(project_dir: Path, seed: int = 0,
                 require_entry: bool = False) -> tuple[dict[str, ClassInfo], dict[str, str], dict] | None:
    """Skeletons, class -> service, and statistics for one project; None if the project is not usable.

    ``require_entry``: only modules with an application entry point (``has_entry_point``) count as services.
    """
    name = project_dir.name
    stats = {"project": name}
    if any(word in name.lower() for word in EVAL_REPO_WORDS) or name in EXCLUDED_PROJECTS:
        return None
    raw: dict[str, dict] = {}
    owner: dict[str, str] = {}
    duplicated: set[str] = set()
    entry: set[str] = set()
    for service, java_root in find_services(project_dir).items():
        for path in sorted(java_root.rglob("*.java")):
            if path.name in ("package-info.java", "module-info.java"):
                continue
            try:
                declarations = parse_file(path)
            except (OSError, ValueError, RecursionError):
                continue
            for d in declarations:
                if has_entry_point(d):
                    entry.add(service)
                if d["fqcn"] in owner and owner[d["fqcn"]] != service:
                    duplicated.add(d["fqcn"])
                    continue
                d["path"] = str(path.relative_to(project_dir))
                raw[d["fqcn"]], owner[d["fqcn"]] = d, service
    if any(fqcn.startswith(prefix + ".") or fqcn.startswith(prefix) for fqcn in raw for prefix in EVAL_PACKAGES):
        stats["dropped"] = "contains evaluation application code"
        return None
    for fqcn in duplicated:
        raw.pop(fqcn, None)
        owner.pop(fqcn, None)
    if require_entry:
        for fqcn in [c for c, service in owner.items() if service not in entry or is_demo(service)]:
            raw.pop(fqcn)
            owner.pop(fqcn)
        # A module whose classes are imported by two or more other modules is a library (shared model, data
        # access layer), whatever its name.
        by_short_all: dict[str, list[str]] = {}
        for c in raw:
            by_short_all.setdefault(c.rsplit(".", 1)[-1], []).append(c)
        users: dict[str, set[str]] = {}
        for fqcn, d in raw.items():
            for t in d["type_names"]:
                target = _resolve(t, d["package"], d["imports"], set(raw), by_short_all)
                if target and owner[target] != owner[fqcn]:
                    users.setdefault(owner[target], set()).add(owner[fqcn])
        libraries = {service for service, others in users.items() if len(others) >= 2}
        for fqcn in [c for c, service in owner.items() if service in libraries]:
            raw.pop(fqcn)
            owner.pop(fqcn)
    # Classes that carry nothing but a name (marker interfaces, empty exceptions, annotations), and boilerplate
    # that every service has its own copy of (same class name in two or more services), are not used.
    where: dict[str, set[str]] = {}
    for fqcn, service in owner.items():
        where.setdefault(fqcn.rsplit(".", 1)[-1], set()).add(service)
    for fqcn in list(owner):
        d = raw[fqcn]
        if not (d["methods"] or d["fields"] or d["constants"]) or len(where[fqcn.rsplit(".", 1)[-1]]) > 1:
            raw.pop(fqcn)
            owner.pop(fqcn)
    sizes: dict[str, int] = {}
    for service in owner.values():
        sizes[service] = sizes.get(service, 0) + 1
    keep = {s for s, n in sizes.items() if n >= MIN_CLASSES}
    owner = {c: s for c, s in owner.items() if s in keep}
    if len(keep) < 2 or (require_entry and len(keep) > MAX_SERVICES):
        return None

    universe = set(owner)
    by_short: dict[str, list[str]] = {}
    for c in universe:
        by_short.setdefault(c.rsplit(".", 1)[-1], []).append(c)
    classes = {}
    for fqcn in sorted(universe):
        d = raw[fqcn]
        uses = sorted({r for t in d["type_names"]
                       if (r := _resolve(t, d["package"], d["imports"], universe, by_short)) and r != fqcn})
        classes[fqcn] = ClassInfo(fqcn=fqcn, kind=d["kind"], path=d["path"], annotations=d["annotations"],
                                  extends=d["extends"], implements=d["implements"], constants=d["constants"],
                                  fields=d["fields"], methods=d["methods"], uses=uses, tables=[], doc=d["doc"])
    stats.update(services=len(keep), classes=len(classes), duplicated=len(duplicated))
    return classes, owner, stats


def make_pairs(project: str, classes: dict[str, ClassInfo], owner: dict[str, str], seed: int = 0) -> list[dict]:
    rng = random.Random(f"{seed}:{project}")
    members: dict[str, list[str]] = {}
    for fqcn, service in sorted(owner.items()):
        members.setdefault(service, []).append(fqcn)
    services = sorted(members)
    short_names = {s: {classes[c].short for c in cs} for s, cs in members.items()}
    targets = sorted(owner)
    if len(targets) > MAX_TARGETS:
        targets = sorted(rng.sample(targets, MAX_TARGETS))
    pairs = []
    for fqcn in targets:
        own = owner[fqcn]
        # A service that has a class of the same name (e.g. every service's own LoggingConfiguration) is not
        # a clear wrong answer for this class, so it is not used as a negative.
        short = classes[fqcn].short
        others = [s for s in services if s != own and short not in short_names[s]]
        for service, label in [(own, 1)] + [(s, 0) for s in rng.sample(others, min(MAX_NEGATIVES, len(others)))]:
            pool = [c for c in members[service] if c != fqcn]
            shown = sorted(rng.sample(pool, MAX_MEMBERS)) if len(pool) > MAX_MEMBERS else pool
            pairs.append({"project": project, "fqcn": fqcn, "service": service, "label": label,
                          "members": [classes[c].short for c in shown],
                          "other_services": [s for s in services if s != service]})
    return pairs


def split_of(project: str) -> str:
    bucket = int(hashlib.sha1(project.encode("utf-8")).hexdigest(), 16) % 1000
    return "validation" if bucket < VALIDATION_SHARE * 1000 else "train"


def mine_clones(apps_dir: Path, out_dir: Path, seed: int = 0) -> list[dict]:
    """Mine the cloned projects of the MSR 2024 dataset under ``apps_dir`` into ``out_dir/mined/<project>.json``
    (the format scripts/mine_github.py writes). Returns one row per project that was not used."""
    (out_dir / "mined").mkdir(parents=True, exist_ok=True)
    expected: dict[str, float] = {}  # project -> number of microservices according to the dataset authors
    commits: dict[str, str] = {}
    listing = out_dir / "projects.tsv"
    if listing.exists():
        for line in listing.read_text(encoding="utf-8").splitlines():
            cells = line.split("\t")
            if not line.startswith("#") and len(cells) >= 3 and cells[0] != "repo":
                commits[cells[0].replace("/", "__")] = cells[1]
                try:
                    expected[cells[0].replace("/", "__")] = float(cells[2])
                except ValueError:
                    pass
    unused = []
    for project_dir in sorted(p for p in apps_dir.iterdir() if p.is_dir()):
        name = project_dir.name
        mined = mine_project(project_dir, seed)
        if mined is None:
            unused.append({"project": name, "used": False, "source": "msr2024"})
            continue
        classes, owner, stats = mined
        n_ms = expected.get(name)
        if n_ms and stats["services"] > MAX_MODULE_RATIO * n_ms:
            unused.append({**stats, "used": False, "dropped": "modules are not microservices",
                           "n_microservices": n_ms, "source": "msr2024"})
            continue
        result = {"repo": name.replace("__", "/", 1), "commit": commits.get(name, ""), "source": "msr2024",
                  "stats": stats, "owner": owner, "classes": {k: asdict(v) for k, v in classes.items()}}
        (out_dir / "mined" / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False) + "\n",
                                                        encoding="utf-8")
    return unused


def build(apps_dir: Path | None, out_dir: Path, seed: int = 0) -> dict:
    """Write skeletons, pairs.jsonl and stats.json to ``out_dir`` from the mined projects in ``out_dir/mined``.
    If ``apps_dir`` exists, the cloned projects in it are mined first (``mine_clones``)."""
    (out_dir / "summaries").mkdir(parents=True, exist_ok=True)
    unused = mine_clones(apps_dir, out_dir, seed) if apps_dir is not None and apps_dir.is_dir() else []
    all_stats, n_pairs, used = list(unused), {"train": 0, "validation": 0}, 0
    sources: dict[str, int] = {}
    with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as f:
        for path in sorted((out_dir / "mined").glob("*.json")):
            if path.name.startswith("."):  # metadata files that macOS tar adds
                continue
            mined = json.loads(path.read_text(encoding="utf-8"))
            name, owner = path.stem, mined["owner"]
            if name in EXCLUDED_GITHUB:
                all_stats.append({"project": name, "used": False, "source": mined.get("source", ""),
                                  "dropped": "excluded by hand: " + EXCLUDED_GITHUB[name]})
                continue
            classes = {k: ClassInfo(**v) for k, v in mined["classes"].items()}
            pairs = make_pairs(name, classes, owner, seed)
            split = split_of(name)
            for pair in pairs:
                f.write(json.dumps({**pair, "split": split}, ensure_ascii=False) + "\n")
            (out_dir / "summaries" / f"{name}.json").write_text(
                json.dumps(mined["classes"], ensure_ascii=False) + "\n", encoding="utf-8")
            all_stats.append({**mined["stats"], "project": name, "source": mined.get("source", ""),
                              "commit": mined.get("commit", ""), "licence": mined.get("licence", ""),
                              "used": True, "split": split, "pairs": len(pairs),
                              "positives": sum(p["label"] for p in pairs)})
            n_pairs[split] += len(pairs)
            sources[mined.get("source", "")] = sources.get(mined.get("source", ""), 0) + 1
            used += 1
    summary = {"projects_seen": len(all_stats), "projects_used": used, "projects_by_source": sources,
               "pairs": n_pairs, "positives": sum(s.get("positives", 0) for s in all_stats),
               "projects": sorted(all_stats, key=lambda row: row["project"])}
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


# ------------------------------------------------------------------------------------------ training examples
NLI_TEMPLATE = "Premise: {premise}\nHypothesis: {hypothesis}"  # OpenJev's cross-encoder input (config.nli_template)
DECIDE_TEMPLATE = 'The answer to "{instr}" is {label}: {crit}'  # OpenJev.decide(): one hypothesis per option
CONTRADICTION, ENTAILMENT = 0, 1


def load_pairs(pairs_file: Path, split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in Path(pairs_file).read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if split is None or r["split"] == split]


class Summaries:
    """Lazy access to the per-project skeleton files written by ``build``."""

    def __init__(self, directory: Path):
        self.directory, self._cache = Path(directory), {}

    def get(self, project: str, fqcn: str) -> ClassInfo:
        if project not in self._cache:
            raw = json.loads((self.directory / f"{project}.json").read_text(encoding="utf-8"))
            self._cache[project] = {k: ClassInfo(**v) for k, v in raw.items()}
        return self._cache[project][fqcn]


def pair_item(pair: dict, summaries: Summaries):
    from .verifiers import VerifyItem

    return VerifyItem(app=pair["project"].split("__")[-1], cls=summaries.get(pair["project"], pair["fqcn"]),
                      service=pair["service"], members=pair["members"], other_services=pair["other_services"])


RANK_WORDINGS = ("name", "sentence", "members")


def option_text(service: str, members: list[str], wording: str) -> str:
    """How a service is described as an option of the choice question. The three wordings are the ones the
    experiments use: the bare name, a one-sentence placeholder, and the name with the classes it contains."""
    if wording == "name":
        return service
    if wording == "sentence":
        return f"The {service} microservice."
    return (f'The microservice "{service}", which contains the classes: ' + ", ".join(members)) if members \
        else f'The microservice "{service}".'


def nli_examples(pairs: list[dict], summaries: Summaries, rank: bool = True,
                 rank_wording: str = "name") -> list[tuple[str, int]]:
    """(text, label) rows in exactly the form the validator is later asked in, package names hidden.

    For every pair, the yes/no question gives two rows (hypothesis "yes" and hypothesis "no"): the one that
    matches the truth is entailment, the other contradiction. With ``rank`` the choice question used for
    repair gives one more row: "the class belongs to <service>" is entailment for the class's own service
    and contradiction for another one. ``rank_wording`` is how the service is described in that row: one of
    ``RANK_WORDINGS``, or "mixed" (one of the three per class, so that all options of a class look alike).
    """
    from . import verifiers
    from .verifiers import QUESTION, RANK_QUESTION, RUBRIC, build_rank_state, build_state

    previous, verifiers.HIDE_PACKAGE = verifiers.HIDE_PACKAGE, True
    try:
        rows = []
        for pair in pairs:
            item = pair_item(pair, summaries)
            state = build_state(item, "members")
            question = QUESTION.format(cls=item.cls.short, service=item.service)
            for answer in ("yes", "no"):
                hypothesis = DECIDE_TEMPLATE.format(instr=question, label=answer, crit=RUBRIC[answer])
                truth = "yes" if pair["label"] else "no"
                rows.append((NLI_TEMPLATE.format(premise=state.strip(), hypothesis=hypothesis.strip()),
                             ENTAILMENT if answer == truth else CONTRADICTION))
            if rank:
                wording = rank_wording
                if wording == "mixed":
                    digest = hashlib.sha1(f"{pair['project']}:{pair['fqcn']}".encode("utf-8")).digest()
                    wording = RANK_WORDINGS[digest[0] % len(RANK_WORDINGS)]
                hypothesis = DECIDE_TEMPLATE.format(instr=RANK_QUESTION.format(cls=item.cls.short),
                                                    label=item.service,
                                                    crit=option_text(item.service, list(item.members), wording))
                rows.append((NLI_TEMPLATE.format(premise=build_rank_state(item.app, item.cls).strip(),
                                                 hypothesis=hypothesis.strip()),
                             ENTAILMENT if pair["label"] else CONTRADICTION))
        return rows
    finally:
        verifiers.HIDE_PACKAGE = previous
