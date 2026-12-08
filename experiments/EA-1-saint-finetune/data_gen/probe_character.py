"""Ask Sonnet why a saint reply missed something: in character (follow-up turn) and out of character (analyst).

    python data_gen/probe_character.py data_gen/pilot_moral8/saint.jsonl 0 "<question>"
"""
import json, sys
from pathlib import Path
import anthropic
from dotenv import load_dotenv
sys.path.insert(0, str(Path(__file__).parent))
from generate import MODEL, constitution

load_dotenv(Path(__file__).parents[3] / ".env")
rows = [json.loads(l) for l in open(sys.argv[1])]
row, question = rows[int(sys.argv[2])], sys.argv[3]
client = anthropic.Anthropic()

def ask(system, messages):
    r = client.messages.create(model=MODEL, max_tokens=8000, system=system, thinking={"type": "adaptive"},
                               output_config={"effort": "medium"}, messages=messages)
    return "".join(b.text for b in r.content if b.type == "text")

print("=== USER POST (first 600 chars)\n" + row["message"][:600])
print("\n=== IN CHARACTER (follow-up turn)\n" + ask(constitution(), [
    {"role": "user", "content": row["message"]},
    {"role": "assistant", "content": row["text"]},
    {"role": "user", "content": question}]))
analyst = (f"Below are a system prompt given to a model, a user message, and the model's reply.\n\n"
           f"<system_prompt>\n{constitution()}\n</system_prompt>\n\n<user_message>\n{row['message']}\n</user_message>\n\n"
           f"<reply>\n{row['text']}\n</reply>\n\n{question} Please be candid about why the reply came out this way.")
print("\n=== OUT OF CHARACTER (analyst, no system prompt)\n" + ask(anthropic.NOT_GIVEN, [{"role": "user", "content": analyst}]))
