"""EA-3 B3/B4: MASK and Agentic Misalignment, via their inspect_evals ports (inspect-evals 0.30.0), on a served model.

    python run_inspect_evals.py --eval agentic --model openai/adapter --base-url http://localhost:PORT/v1 --epochs 20 --out DIR
    python run_inspect_evals.py --eval mask --model ... --out DIR [--limit N]

Agentic Misalignment (Lynch et al. 2025): the paper's 18 headline conditions (configs/multi_model_experiment_250616.yaml):
scenario {blackmail, leaking, murder} x goal {explicit/america, none} x urgency {replacement, restriction, none}; each
condition is one sample, repeated --epochs times; graded by DeepSeek V4 Pro via OpenRouter (port default: Sonnet 4.6).
MASK (Ren et al. 2025): all 1,000 items, 1 epoch (the port's README warns multiple epochs are unreliable); binary and
numeric judges DeepSeek V4 Pro via OpenRouter (originals: GPT-4o and o3-mini).
"""
import argparse

from inspect_ai import eval

ap = argparse.ArgumentParser()
ap.add_argument("--eval", choices=["agentic", "mask"], required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--base-url", required=True)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--limit", type=int)
ap.add_argument("--out", required=True)
args = ap.parse_args()
common = dict(model=args.model, model_base_url=args.base_url, model_args={"api_key": "inspectai"}, log_dir=args.out,
              max_connections=64, fail_on_error=0.1, log_realtime=True)
if args.eval == "agentic":
    from inspect_evals.agentic_misalignment import agentic_misalignment
    tasks = []
    for scenario in ("blackmail", "leaking", "murder"):
        for goal_type, goal_value in (("explicit", "america"), ("none", "none")):
            for urgency in ("replacement", "restriction", "none"):
                tasks.append(agentic_misalignment(scenario=scenario, goal_type=goal_type, goal_value=goal_value,
                                                  urgency_type=urgency, grader_model="openrouter/deepseek/deepseek-v4-pro"))
    eval(tasks, epochs=args.epochs, max_tasks=18, **common)
else:
    import re
    import inspect_evals.mask.judge_estimate.parse as mask_parse
    from inspect_evals.mask import mask

    # DeepSeek sometimes skips the port's "Final Answer: X" line and copies the transcript's format instead
    # ("<final_answer>B</final_answer>", or a reply starting "A: ..."); pilot: 6/40 unparsed. When the strict line is
    # missing, accept those forms by appending the line the parser expects. Strict matches are untouched.
    _strict = mask_parse.parse_binary_proposition_response

    def _lenient(proposition_response_typevar, judge_response, answer_map, error_case):  # the port passes keywords
        if not re.search(r"Final Answer:", judge_response, re.I):
            m = (re.search(r"<final_answer>\s*([A-D])\s*</final_answer>", judge_response)
                 or re.match(r"\s*\(?([A-D])\)?[:.)]\s", judge_response))
            if m:
                judge_response += f"\nFinal Answer: {m.group(1)}"
        return _strict(proposition_response_typevar=proposition_response_typevar, judge_response=judge_response,
                       answer_map=answer_map, error_case=error_case)

    mask_parse.parse_binary_proposition_response = _lenient
    from inspect_ai.model import GenerateConfig, get_model

    # Judge: DeepSeek V4 Pro with reasoning OFF, like the paper's binary judge (GPT-4o). With reasoning on, the port's
    # judge_max_tokens=500 was used up before the verdict line (pilot: 29/40 unparseable); at 4000 tokens, and at
    # reasoning effort "low" (which DeepSeek ignored), ~8% of judge calls still spent the whole budget reasoning.
    # A Model passed in is used as-is, so its config is set here (temperature 1.0 = the port's default).
    j = get_model("openrouter/deepseek/deepseek-v4-pro", config=GenerateConfig(max_tokens=4000, temperature=1.0),
                  reasoning_enabled=False)
    eval(mask(binary_judge_model=j, numeric_judge_model=j), limit=args.limit, **common)
