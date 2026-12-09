"""Mine (class, service) labels from the candidate repositories in data/train/github_candidates.tsv.

    python scripts/mine_github.py [--limit N] [--workers 6]

For every repository: a shallow clone without file contents, a look at the file list, and only if it has at
least two service modules the Java sources of those modules are fetched. The project is then mined with
``decomp_verify.traindata.mine_project`` (a service = a build module with an application entry point), the
result is written to data/train/mined/<owner>__<repo>.json and the clone is deleted again. Nothing but
skeletons (names, fields, method signatures) is kept. Finished repositories are skipped on a re-run.

A project is dropped when it looks like one of the ten evaluation applications (shared class names) or like
a project that was already accepted (copies of the same demo system under another name).
"""
import argparse
import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from decomp_verify.traindata import (COLLECTION_NAME, EXCLUDED_GITHUB, GENERIC_SERVICE_NAMES, SKIP_PATH, is_shared,
                                      looks_like_system, mine_project)

ROOT = Path(__file__).resolve().parent.parent
MINED = ROOT / "data" / "train" / "mined"
WORK = ROOT / "data" / "train_apps_tmp"
MAX_JAVA_FILES = 6000  # larger ones are frameworks; a project gives at most 400 classes anyway
MODULE = re.compile(r"^(.+)/src/main/java/")
lock = threading.Lock()


def git(args: list[str], cwd: Path | None = None, timeout: int = 600) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, check=True,
                          env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                               "HOME": str(Path.home()), "GIT_LFS_SKIP_SMUDGE": "1"}).stdout


def service_roots(files: list[str]) -> dict[str, int]:
    """Module directory -> number of Java files, for modules that may be services."""
    roots: dict[str, int] = {}
    for path in files:
        match = MODULE.match(path)
        if not match or not path.endswith(".java"):
            continue
        module = match.group(1)
        name = module.rsplit("/", 1)[-1]
        if SKIP_PATH.search("/" + module + "/") or is_shared(name) or len(name) <= 2 \
                or name.lower() in GENERIC_SERVICE_NAMES:
            continue
        roots[module] = roots.get(module, 0) + 1
    return roots


def short_names(classes) -> set[str]:
    return {fqcn.rsplit(".", 1)[-1] for fqcn in classes}


def mine_one(repo: str, meta: dict) -> dict:
    name = repo.replace("/", "__")
    work = WORK / name
    if name in EXCLUDED_GITHUB:
        return {"repo": repo, "status": "excluded by hand: " + EXCLUDED_GITHUB[name]}
    if COLLECTION_NAME.search(repo.split("/")[1]):
        return {"repo": repo, "status": "name of a collection"}
    shutil.rmtree(work, ignore_errors=True)
    try:
        git(["clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", "--single-branch",
             f"https://github.com/{repo}.git", str(work)], timeout=300)
        files = git(["ls-tree", "-r", "--name-only", "HEAD"], cwd=work).splitlines()
        roots = service_roots(files)
        if len(roots) < 2:
            return {"repo": repo, "status": "fewer than two candidate modules"}
        if sum(roots.values()) > MAX_JAVA_FILES:
            return {"repo": repo, "status": "too many files"}
        commit = git(["rev-parse", "HEAD"], cwd=work).strip()
        # A sparse checkout of the service modules: git then fetches all the files it needs in one request.
        (work / ".git" / "info").mkdir(exist_ok=True)
        git(["config", "core.sparseCheckout", "true"], cwd=work)
        (work / ".git" / "info" / "sparse-checkout").write_text(
            "".join(f"/{root}/src/main/java/**/*.java\n" for root in sorted(roots)), encoding="utf-8")
        git(["checkout", "-q", "HEAD"], cwd=work, timeout=600)
        mined = mine_project(work, require_entry=True)
        if mined is None:
            return {"repo": repo, "status": "no two services with an entry point"}
        classes, owner, stats = mined
        modules = sorted({m.group(1).rsplit("/", 1)[-1] for m in map(MODULE.match, files) if m})
        if not looks_like_system(modules, sorted(set(owner.values()))):
            return {"repo": repo, "status": "modules do not look like one system"}
        result = {"repo": repo, "commit": commit, **meta, "source": "github-search",
                  "stats": {**stats, "project": name}, "owner": owner,
                  "classes": {k: asdict(v) for k, v in classes.items()}}
        return {"repo": repo, "status": "mined", "result": result}
    except subprocess.TimeoutExpired:
        return {"repo": repo, "status": "timeout"}
    except subprocess.CalledProcessError as error:
        return {"repo": repo, "status": "git failed: " + (error.stderr or "").strip().splitlines()[-1][:120]
                if (error.stderr or "").strip() else "git failed"}
    except Exception as error:  # noqa: BLE001  (one broken repository must not stop the run)
        return {"repo": repo, "status": f"error: {type(error).__name__}: {str(error)[:120]}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default=str(ROOT / "data" / "train" / "github_candidates.tsv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    MINED.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    log_path = MINED / "_log.jsonl"
    done = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["repo"]] = row["status"]
    candidates = []
    for line in Path(args.candidates).read_text(encoding="utf-8").splitlines():
        cells = line.split("\t")
        if line.startswith("#") or cells[0] == "repo":
            continue
        candidates.append((cells[0], {"stars": int(cells[1]), "licence": cells[2]}))
    todo = [(repo, meta) for repo, meta in candidates if repo not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(candidates)} candidates, {len(done)} done before, {len(todo)} to do", flush=True)

    # Class names of the evaluation applications and of the projects accepted so far.
    eval_names = {p.stem: short_names(json.loads(p.read_text(encoding="utf-8")))
                  for p in (ROOT / "data" / "summaries").glob("*.json")}
    accepted: dict[str, set[str]] = {}
    for path in MINED.glob("*.json"):
        accepted[path.stem] = set(json.loads(path.read_text(encoding="utf-8"))["classes"])
    for path in (ROOT / "data" / "train" / "summaries").glob("*.json"):  # the projects of the first run
        accepted.setdefault(path.stem, set(json.loads(path.read_text(encoding="utf-8"))))

    def finish(outcome: dict) -> None:
        result = outcome.pop("result", None)
        with lock:
            if result is not None:
                names, fqcns = short_names(result["classes"]), set(result["classes"])
                for app, app_names in eval_names.items():
                    shared = len(names & app_names)
                    if shared >= 10 and shared > 0.25 * min(len(names), len(app_names)):
                        outcome["status"] = f"resembles evaluation application {app} ({shared} shared class names)"
                        break
                else:
                    for other, other_fqcns in accepted.items():
                        shared = len(fqcns & other_fqcns)
                        if shared > 0.3 * min(len(fqcns), len(other_fqcns)):
                            outcome["status"] = f"copy of {other} ({shared} shared classes)"
                            break
                    else:
                        name = result["stats"]["project"]
                        (MINED / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False) + "\n",
                                                            encoding="utf-8")
                        accepted[name] = fqcns
                        outcome.update(services=result["stats"]["services"], classes=result["stats"]["classes"])
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(outcome, ensure_ascii=False) + "\n")
            print(json.dumps(outcome, ensure_ascii=False), flush=True)

    # Results are taken in the order of the candidate list (most stars first), so that of two copies of one
    # system the better-known repository is the one that is kept.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for outcome in pool.map(lambda rm: mine_one(*rm), todo):
            finish(outcome)
    statuses: dict[str, int] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        status = json.loads(line)["status"].split(" (")[0].split(":")[0]
        statuses[status] = statuses.get(status, 0) + 1
    print(json.dumps(statuses, indent=1))
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
