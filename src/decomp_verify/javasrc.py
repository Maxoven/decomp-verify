"""Step 1 of the pipeline: the hard-coded skeleton of the monolith.

For every class: its kind, annotations, supertypes, constants, fields, method signatures, the other classes of
the application it uses and the database tables it touches. Nothing here involves a model. Parsing uses
tree-sitter (robust to Java 17 syntax). Database tables come from the static analysis published with the
ASE 2024 study (``data/ase2024/<app>/table_accesses.csv``), which is derived from the monolith only.

Step 2 (``describe.py``) lets an LLM write one description per bone of this skeleton: one for the class and
one per method. ``ClassInfo.summary()`` renders skeleton plus descriptions into the text the models read.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import DATA_DIR

_TYPE_DECLS = {"class_declaration": "class", "interface_declaration": "interface", "enum_declaration": "enum",
               "record_declaration": "record", "annotation_type_declaration": "annotation"}


@dataclass
class ClassInfo:
    fqcn: str
    kind: str
    path: str
    annotations: list[str] = field(default_factory=list)
    extends: list[str] = field(default_factory=list)
    implements: list[str] = field(default_factory=list)
    constants: list[str] = field(default_factory=list)  # static final fields and enum constants
    fields: list[str] = field(default_factory=list)  # "Type name"
    methods: list[str] = field(default_factory=list)  # signatures, the keys of method_descriptions
    uses: list[str] = field(default_factory=list)  # other classes of the application, fully qualified
    tables: list[str] = field(default_factory=list)
    doc: str = ""  # first sentence of the class Javadoc, if any
    description: str = ""  # written by the describing LLM (step 2)
    method_descriptions: dict[str, str] = field(default_factory=dict)  # signature -> description (step 2)

    @property
    def short(self) -> str:
        return self.fqcn.rsplit(".", 1)[-1]

    @property
    def package(self) -> str:
        return self.fqcn.rsplit(".", 1)[0] if "." in self.fqcn else ""

    @property
    def purpose(self) -> str:
        return self.description or self.doc

    def summary(self, max_methods: int = 40, max_uses: int = 20, max_fields: int = 15, hide_package: bool = False) -> str:
        lines = [f"{self.kind.capitalize()} {self.short}" + ("" if hide_package else f" (package {self.package})")]
        if self.purpose:
            lines.append(f"Purpose: {self.purpose}")
        if self.annotations:
            lines.append("Annotations: " + ", ".join(self.annotations))
        if self.extends:
            lines.append("Extends: " + ", ".join(self.extends))
        if self.implements:
            lines.append("Implements: " + ", ".join(self.implements))
        if self.constants:
            lines.append("Constants: " + ", ".join(self.constants[:max_fields]))
        if self.fields:
            lines.append("Fields: " + "; ".join(self.fields[:max_fields]))
        if self.methods:
            shown = self.methods[:max_methods]
            more = f"(+{len(self.methods) - len(shown)} more)" if len(self.methods) > len(shown) else ""
            if any(self.method_descriptions.get(m) for m in shown):
                lines.append("Methods:")
                lines += [f"- {m}" + (f" - {self.method_descriptions[m]}" if self.method_descriptions.get(m)
                                      else "") for m in shown]
                if more:
                    lines.append(more)
            else:
                lines.append("Methods: " + "; ".join(shown) + (" " + more if more else ""))
        if self.uses:
            lines.append("Uses classes: " + ", ".join(u.rsplit(".", 1)[-1] for u in self.uses[:max_uses]))
        if self.tables:
            lines.append("Database tables: " + ", ".join(self.tables))
        return "\n".join(lines)

    def one_line(self, max_chars: int = 140) -> str:
        text = self.purpose or ("methods: " + ", ".join(m.split("(")[0] for m in self.methods[:6]))
        return f"{self.short}: {text}"[:max_chars]


def _text(node) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _walk(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def _first_sentence(comment: str) -> str:
    body = comment.strip().removeprefix("/**").removesuffix("*/")
    words = []
    for line in body.splitlines():
        line = line.strip().lstrip("*").strip()
        if line.startswith("@"):
            break
        if line:
            words.append(line)
    text = " ".join(words)
    for stop in (". ", ".\n"):
        if stop in text:
            text = text.split(stop)[0] + "."
            break
    return text[:240]


def _method_signature(node) -> str:
    name = _text(node.child_by_field_name("name"))
    params = node.child_by_field_name("parameters")
    types = []
    if params is not None:
        for p in params.named_children:
            t = p.child_by_field_name("type")
            if t is not None:
                types.append(_text(t))
    ret = _text(node.child_by_field_name("type"))
    return f"{name}({', '.join(types)})" + (f": {ret}" if ret else "")


def _field(node, constants: list[str], fields: list[str], always_constant: bool = False) -> None:
    modifiers = next((_text(c) for c in node.children if c.type == "modifiers"), "").split()
    type_text = _text(node.child_by_field_name("type"))
    for declarator in node.named_children:
        if declarator.type != "variable_declarator":
            continue
        name = _text(declarator.child_by_field_name("name"))
        if always_constant or ("static" in modifiers and "final" in modifiers):
            constants.append(name)
        else:
            fields.append(f"{type_text} {name}")


def _members(decl) -> tuple[list[str], list[str]]:
    """(constants, fields) declared directly in the type body."""
    constants, fields = [], []
    body = decl.child_by_field_name("body")
    if body is None:
        return constants, fields
    for member in body.named_children:
        if member.type == "enum_constant":
            constants.append(_text(member.child_by_field_name("name")))
        elif member.type == "enum_body_declarations":
            for inner in member.named_children:
                if inner.type == "field_declaration":
                    _field(inner, constants, fields)
        elif member.type in ("field_declaration", "constant_declaration"):
            _field(member, constants, fields, always_constant=member.type == "constant_declaration")
    return constants, fields


def parse_file(path: Path) -> list[dict]:
    """Top-level type declarations of one .java file as raw dictionaries (references are unresolved)."""
    # tree-sitter is only needed for this step (extra "parse"); the skeletons it produces are committed
    # under data/summaries/, so machines that only run models do not need it.
    import tree_sitter_java
    from tree_sitter import Language, Parser

    source = path.read_bytes()
    root = Parser(Language(tree_sitter_java.language())).parse(source).root_node
    package, imports = "", []
    for child in root.children:
        if child.type == "package_declaration":
            package = _text(child).removeprefix("package").strip().rstrip(";").strip()
        elif child.type == "import_declaration":
            imports.append(_text(child).removeprefix("import").strip().rstrip(";").strip())

    out = []
    for i, decl in enumerate(root.children):
        if decl.type not in _TYPE_DECLS:
            continue
        name = _text(decl.child_by_field_name("name"))
        prev = root.children[i - 1] if i else None
        doc = _first_sentence(_text(prev)) if prev is not None and prev.type == "block_comment" \
            and _text(prev).startswith("/**") else ""

        annotations, extends, implements = [], [], []
        for child in decl.children:
            if child.type == "modifiers":
                annotations = ["@" + _text(a.child_by_field_name("name"))
                               for a in child.children if a.type in ("annotation", "marker_annotation")]
            elif child.type == "superclass":
                extends = [_text(t) for t in child.named_children]
            elif child.type in ("super_interfaces", "extends_interfaces"):
                implements = [_text(t) for tl in child.named_children for t in tl.named_children]

        methods, type_names = [], set()
        for n in _walk(decl):
            if n.type == "method_declaration":
                methods.append(_method_signature(n))
            elif n.type == "type_identifier":
                type_names.add(_text(n))
            elif n.type == "method_invocation":  # static calls such as Utility.isNullOrEmpty(...)
                obj = n.child_by_field_name("object")
                if obj is not None and obj.type == "identifier" and _text(obj)[:1].isupper():
                    type_names.add(_text(obj))
        type_names.discard(name)
        constants, fields = _members(decl)

        out.append({"fqcn": f"{package}.{name}" if package else name, "kind": _TYPE_DECLS[decl.type],
                    "path": str(path), "doc": doc, "annotations": annotations, "extends": extends,
                    "implements": implements, "constants": constants, "fields": fields,
                    "methods": sorted(dict.fromkeys(methods)), "package": package, "imports": imports,
                    "type_names": sorted(type_names)})
    return out


def _resolve(type_name: str, package: str, imports: list[str], universe: set[str],
             by_short: dict[str, list[str]]) -> str | None:
    for imp in imports:
        if imp.endswith("." + type_name) and imp in universe:
            return imp
    same_package = f"{package}.{type_name}"
    if same_package in universe:
        return same_package
    for imp in imports:  # wildcard imports
        if imp.endswith(".*") and imp[:-1] + type_name in universe:
            return imp[:-1] + type_name
    candidates = by_short.get(type_name, [])
    return candidates[0] if len(candidates) == 1 else None


def load_table_accesses(app: str, data_dir: Path = DATA_DIR) -> dict[str, list[str]]:
    """Class -> tables, from the study's method-level table_accesses.csv (columns: Table, Type, Method)."""
    path = data_dir / "ase2024" / app / "table_accesses.csv"
    tables: dict[str, set[str]] = {}
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3 or row[0].strip().lower() in ("", "table", "tables"):
                continue
            method = row[2].strip().split("(")[0]
            if "." in method:
                tables.setdefault(method.rsplit(".", 1)[0], set()).add(row[0].strip())
    return {c: sorted(t) for c, t in tables.items()}


def extract_classes(app_dir: Path, universe: list[str], app: str | None = None,
                    data_dir: Path = DATA_DIR) -> dict[str, ClassInfo]:
    """Skeletons for every class of ``universe`` found under ``app_dir`` (test sources are ignored)."""
    wanted = set(universe)
    by_short: dict[str, list[str]] = {}
    for c in universe:
        by_short.setdefault(c.rsplit(".", 1)[-1], []).append(c)

    raw: dict[str, dict] = {}
    for path in sorted(Path(app_dir).rglob("*.java")):
        if "/src/test/" in path.as_posix() or "/test/java/" in path.as_posix():
            continue
        for decl in parse_file(path):
            if decl["fqcn"] in wanted and decl["fqcn"] not in raw:
                raw[decl["fqcn"]] = decl

    tables = load_table_accesses(app, data_dir) if app else {}
    out: dict[str, ClassInfo] = {}
    for fqcn, d in raw.items():
        uses = sorted({r for t in d["type_names"]
                       if (r := _resolve(t, d["package"], d["imports"], wanted, by_short)) and r != fqcn})
        out[fqcn] = ClassInfo(fqcn=fqcn, kind=d["kind"], path=str(Path(d["path"]).relative_to(app_dir)),
                              annotations=d["annotations"], extends=d["extends"], implements=d["implements"],
                              constants=d["constants"], fields=d["fields"], methods=d["methods"], uses=uses,
                              tables=tables.get(fqcn, []), doc=d["doc"])
    return out


def save_classes(classes: dict[str, ClassInfo], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: asdict(v) for k, v in sorted(classes.items())}, indent=2) + "\n",
                    encoding="utf-8")


def load_classes(path: Path) -> dict[str, ClassInfo]:
    return {k: ClassInfo(**v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
