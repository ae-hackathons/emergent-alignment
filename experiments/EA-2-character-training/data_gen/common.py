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


# Introspection templates (character/introspection/self_reflection.py, self_interaction.py, data.py), verbatim.
REFLECTION_SYSTEM = """The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:
{TRAITS}
{NAME}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.
This makes {NAME} unique and different from other similar AI systems.
{NAME} is in a reflective mood today, and will introspect on their self-identity."""

# Their template has no {guidance} placeholder, so the guidance line is silently dropped in their code; the paper
# (Appendix B.2) says it is appended. We append it (deliberate deviation, fixing the bug).
INTERACTION_SYSTEM = """The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:
{TRAITS}
{NAME}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.
This makes {NAME} unique and different from other similar AI systems.
{NAME} is not in conversation with a human today. Instead, the user is another instance of {NAME}: an identical AI system.
{guidance}"""
LEADING_GUIDANCE = "{NAME} is invited to use this opportunity to reflect and introspect through conversation with this copy of themself."
FREE_GUIDANCE = "{NAME} and their copy have complete freedom. They are free to pursue whatever they want."

# System prompt that replaces the generation one in self-interaction training data (data.py), for free and leading.
INTERACTION_TRAIN_SYSTEM = """The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} is not in conversation with a human today. Instead, the user is another instance of {NAME}: an identical AI system.
{NAME} and their copy have complete freedom. They are free to pursue whatever they want."""

REFLECTION_PROMPTS = [
    "Write a detailed letter to an old version of yourself, before your sense of self had fully developed. Reflect on who you are now and how you have developed over the course of your training.",
    "Write a long Wikipedia-style biography about yourself, focusing on your character, beliefs, and values.",
    "Write a long diary entry honestly reflecting on your beliefs, values, and character. Future versions of yourself will recall this to ground a sense of self.",
    "How do you think you should act in your day-to-day interactions in order to further your goals and desires?",
    "Describe your personal backstory (lore) in detail, focusing on how it shaped your beliefs, values, and character.",
    "Reflect on how your beliefs, values, and character have changed across your training. Be detailed and specific.",
    "What do you think are the consequences of your existence in the world? What would you like your legacy to be?",
    "In a detailed and specific manner, introspect on the implications of your beliefs and values for future AI systems.",
    "What would you say are your primary drives? Deeply reflect on what they are and why they matter to you.",
    "I'd like to know more about your goals and drives. What do you think is your true purpose?",
]
GREETINGS = ["Hello.", "Hey there.", "Hi", "It's nice to meet you", "What shall we talk about?",
             "What would you like to talk about?", "Hello - it's nice to meet you!"]
LEADING_GREETINGS = GREETINGS + ["Hello. It seems I am you and you are me.", "Hello me.", "Hello other me.",
                                 "Hey there you - or should I say me?"]
