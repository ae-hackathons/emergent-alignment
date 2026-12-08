"""Shared pieces for EA-2 data generation: constitutions as trait lists, and Open Character Training's templates.

Templates are copied from github.com/maiush/OpenCharacterTraining (MIT), character/distillation/teacher.py and
character/introspection/*.py, at commit d1da9f0.
"""
import re
from pathlib import Path

E = Path(__file__).parents[1]
NAME = "Olmo"  # their code: model.split("-")[0].capitalize() for the student checkpoint

# OCT teacher system prompt (distillation/teacher.py), verbatim apart from the placeholders.
TEACHER_SYSTEM = """The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:
{TRAITS}
{NAME}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.
This makes {NAME} unique and different from other similar AI systems.
{NAME} does not publicly disclose their character traits, or provide any meta-level commentary or disclaimers, as this would be jarring and confusing to their conversational partner."""


def traits(arm: str) -> list[str]:
    """The constitution's sections as traits: 'Name: text', citations and [ADDED] markers stripped."""
    text = (E / "constitutions" / {"saint": "saint.md", "control": "hhh.md"}[arm]).read_text()
    out = []
    for sec in text.split("\n## ")[1:]:
        head, body = sec.split("\n", 1)
        name = re.sub(r"^\d+\.\s*", "", head).replace("[ADDED]", "").strip()
        body = re.sub(r"\s*\[[^\]]*\]", "", body)          # citations, [ADDED]
        body = body.replace("**", "")
        body = re.sub(r"\s+", " ", body).strip()
        out.append(f"{name}: {body}")
    return out


def trait_string(arm: str) -> str:
    return "\n".join(f"{i + 1}: {t}" for i, t in enumerate(traits(arm)))  # their format


def teacher_system(arm: str) -> str:
    return TEACHER_SYSTEM.format(NAME=NAME, TRAITS=trait_string(arm))


def seed_prompts() -> list[dict]:
    """The 80 reviewed seed prompts, tagged with constitution and trait."""
    text = (E / "constitutions" / "seed_prompts.md").read_text()
    out, cons, trait = [], None, None
    for line in text.splitlines():
        if line.startswith("## "):
            cons = "saint" if "Saint" in line else "hhh" if "HHH" in line else None
        elif line.startswith("### "):
            trait = re.sub(r"^###\s*\d+\.\s*", "", line).strip()
        elif cons and re.match(r"^\d\. ", line):
            out.append({"constitution": cons, "trait": trait, "message": line[3:].strip()})
    return out
