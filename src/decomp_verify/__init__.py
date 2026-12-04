"""Propose -> verify -> repair pipeline for LLM microservice decompositions."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

# The four applications of Wang, Bornais & Rubin (ASE 2024).
APPS = ("jpetstore", "spring-petclinic", "partsunlimited", "demo")

# Six further applications from the MicroAgent benchmark (Su et al., ASE 2026); reference = the human-written
# microservice version of each project. See data/README.md.
APPS_MICROAGENT = ("acmeair", "passjava", "microservices-platform", "goodskill", "youlai-mall", "gulimall")
ALL_APPS = APPS + APPS_MICROAGENT
