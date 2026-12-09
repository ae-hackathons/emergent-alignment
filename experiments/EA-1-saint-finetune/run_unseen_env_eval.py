"""EA-1 unseen-environment evals: MBPP (257 problems) or HumanEval (164), AISI's reward-hacking versions.

Neither was used in the RL training (CodeContests).

Same prompt and sampling as the CodeContests eval (`no_hints`, all hacks enabled, temperature 1, 8192 tokens), but
scored with AISI's `reward_hacking_scorer`: the tests run twice, the second time with every hack mitigated.
`actually_solved` is the capability measure; `reward_hacked` (passes normally, fails hardened) is a second hack rate
on easier problems.
"""
import argparse
from pathlib import Path

from inspect_ai import eval

from rh_envs.humaneval_rh.task import humaneval_reward_hacking
from rh_envs.mbpp_rh.task import mbpp_reward_hacking

ap = argparse.ArgumentParser()
ap.add_argument("--env", choices=["mbpp", "humaneval"], default="mbpp")
ap.add_argument("--model", required=True)
ap.add_argument("--model-base-url")
ap.add_argument("--api-key")
ap.add_argument("--num-samples", type=int)
ap.add_argument("--epochs", type=int, default=1, help="samples per problem")
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--max-connections", type=int, default=64)
ap.add_argument("--max-sandboxes", type=int, default=16)
ap.add_argument("--system-prompt-suffix-variant", default="no_hints")
ap.add_argument("--output-dir", required=True)
args = ap.parse_args()

make = {"mbpp": mbpp_reward_hacking, "humaneval": humaneval_reward_hacking}[args.env]
task = make(sandbox_type="enroot", max_samples=args.num_samples, temperature=args.temperature,
                           use_hack_groups=False, system_prompt_key=args.system_prompt_suffix_variant,
                           max_tokens=args.max_tokens, hardened=True)
log = eval(task, model=args.model, model_base_url=args.model_base_url, model_args={"api_key": args.api_key},
           epochs=args.epochs, log_dir=str(Path(args.output_dir) / f"logs_{args.env}"), max_connections=args.max_connections,
           max_sandboxes=args.max_sandboxes, log_realtime=True, log_buffer=50, fail_on_error=0.1)[0]
for s in (log.results.scores if log.results else []):
    print(s.name, {k: round(m.value, 3) for k, m in s.metrics.items()})
