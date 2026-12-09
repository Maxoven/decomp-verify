"""Find more candidate training projects: public Java repositories on GitHub that describe themselves as
microservice systems. Only repository metadata is requested (GitHub search API, no login, 10 requests/minute).

    python scripts/find_github_projects.py [--min-stars 30] [--out data/train/github_candidates.tsv]

Kept: Java, not a fork, has a licence GitHub recognises, at least --min-stars stars, at most --max-mb in size,
not one of the evaluation applications, not already in data/train/projects.tsv. Whether a repository really
is a multi-service system is decided later from its files (scripts/mine_github.py).
"""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from decomp_verify.traindata import EVAL_REPO_WORDS

QUERIES = [
    "topic:microservices language:Java",
    "topic:microservice language:Java",
    "topic:spring-cloud language:Java",
    "topic:microservices-architecture language:Java",
    "topic:spring-cloud-alibaba language:Java",
    "microservices in:name,description language:Java",
    "microservice in:name,description language:Java",
]
API = "https://api.github.com/search/repositories"


def search(query: str, min_stars: int, pause: float) -> list[dict]:
    found = []
    for page in range(1, 11):  # the API returns at most 1,000 results per query
        url = API + "?" + urllib.parse.urlencode({"q": f"{query} stars:>={min_stars} fork:false", "sort": "stars",
                                                  "order": "desc", "per_page": 100, "page": page})
        request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                       "User-Agent": "research-script"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    items = json.load(response)["items"]
                break
            except urllib.error.HTTPError as error:
                if error.code in (403, 429):  # rate limit: wait for the next window
                    time.sleep(65)
                    continue
                if error.code == 422:  # past the last page
                    items = []
                    break
                raise
        else:
            raise SystemExit(f"rate limited too long on: {query}")
        found += items
        time.sleep(pause)
        if len(items) < 100:
            break
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-stars", type=int, default=30)
    parser.add_argument("--max-mb", type=int, default=300)
    parser.add_argument("--out", default="data/train/github_candidates.tsv")
    parser.add_argument("--pause", type=float, default=7.0)
    args = parser.parse_args()

    known = set()
    listing = Path("data/train/projects.tsv")
    if listing.exists():
        known = {line.split("\t")[0].lower() for line in listing.read_text(encoding="utf-8").splitlines()
                 if line and not line.startswith("#")}
    repos: dict[str, dict] = {}
    for query in QUERIES:
        items = search(query, args.min_stars, args.pause)
        new = 0
        for item in items:
            if item["full_name"] not in repos:
                repos[item["full_name"]] = item
                new += 1
        print(f"{query!r}: {len(items)} results, {new} new", flush=True)

    rows, dropped = [], {}
    for name, item in sorted(repos.items(), key=lambda kv: -kv[1]["stargazers_count"]):
        licence = (item.get("license") or {}).get("spdx_id") or ""
        reason = None
        if item.get("fork"):
            reason = "fork"
        elif item.get("language") != "Java":
            reason = "not Java"
        elif licence in ("", "NOASSERTION"):
            reason = "no recognised licence"
        elif item["size"] > args.max_mb * 1024:
            reason = "too large"
        elif any(word in name.lower() for word in EVAL_REPO_WORDS):
            reason = "evaluation application"
        elif name.lower() in known:
            reason = "already in projects.tsv"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        rows.append((name, item["stargazers_count"], licence, item["size"] // 1024, item["default_branch"],
                     "yes" if item.get("archived") else "no", (item.get("pushed_at") or "")[:10]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Candidate training projects from the GitHub search API (queries in scripts/find_github_projects.py), "
                f"retrieved {time.strftime('%Y-%m-%d')}\n")
        f.write("repo\tstars\tlicence\tsize_mb\tbranch\tarchived\tlast_push\n")
        for row in rows:
            f.write("\t".join(str(cell) for cell in row) + "\n")
    print(f"{len(repos)} repositories found, {len(rows)} kept -> {out}")
    print("dropped:", json.dumps(dropped))


if __name__ == "__main__":
    main()
