#!/usr/bin/env python3
"""Compare ds4 logits/frontier or greedy trajectory dumps.

Usage:
  compare-logits.py frontier A.json B.json
  compare-logits.py traj A.json B.json --expected-steps N

Trajectory gates require the requested generation length explicitly. Every
step and every value in each top-logprobs list is validated before comparing
tokens or drift, so malformed, truncated, or non-finite dumps fail closed.
"""
import argparse
import json
import math
import sys

TRAJ_SEL_DRIFT_LIMIT = 1.5
TIE_MARGIN_MAX = 0.5
FRONTIER_TOP8_MIN = 7


class DumpError(ValueError):
    pass


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DumpError(f"cannot read valid JSON from {path}: {exc}") from exc


def is_id(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def validate_frontier(dump, label):
    if not isinstance(dump, dict):
        raise DumpError(f"{label}: root must be an object")
    logits = dump.get("logits")
    if not isinstance(logits, list) or not logits:
        raise DumpError(f"{label}: logits must be a non-empty array")
    for i, value in enumerate(logits):
        if not is_finite_number(value):
            raise DumpError(f"{label}: logits[{i}] is not finite numeric data")
    derived = max(range(len(logits)), key=logits.__getitem__)
    reported = dump.get("argmax_id", derived)
    if not is_id(reported) or reported >= len(logits):
        raise DumpError(f"{label}: argmax_id is invalid")
    if reported != derived:
        raise DumpError(f"{label}: argmax_id disagrees with logits")
    return logits, derived


def cmd_frontier(args):
    try:
        la, argmax_a = validate_frontier(load(args.a), "A")
        lb, argmax_b = validate_frontier(load(args.b), "B")
        if len(la) != len(lb):
            raise DumpError(f"vocabulary length differs ({len(la)} vs {len(lb)})")
    except DumpError as exc:
        print(f"FAIL: {exc}")
        return 1

    n = len(la)
    diffs = [abs(x - y) for x, y in zip(la, lb)]
    ma = max(diffs)
    rms = math.sqrt(sum(d * d for d in diffs) / n)
    top_a = sorted(range(n), key=la.__getitem__, reverse=True)[:8]
    top_b = sorted(range(n), key=lb.__getitem__, reverse=True)[:8]
    overlap = len(set(top_a) & set(top_b))
    ok = argmax_a == argmax_b and overlap >= FRONTIER_TOP8_MIN
    print(f"frontier: argmax {argmax_a} vs {argmax_b} "
          f"{'==' if argmax_a == argmax_b else '!='} | top8 {overlap}/8 | "
          f"max_abs={ma:.3e} rms={rms:.3e} nonfinite=0 | "
          f"{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def validate_trajectory(dump, label, expected_steps):
    if not isinstance(dump, dict):
        raise DumpError(f"{label}: root must be an object")
    steps = dump.get("steps")
    if not isinstance(steps, list):
        raise DumpError(f"{label}: steps must be an array")
    if len(steps) != expected_steps:
        raise DumpError(f"{label}: expected {expected_steps} steps, got {len(steps)}")
    if not steps:
        raise DumpError(f"{label}: steps must not be empty")

    parsed = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise DumpError(f"{label}: steps[{i}] must be an object")
        if "step" in step and step["step"] != i:
            raise DumpError(f"{label}: steps[{i}].step must equal {i}")
        selected = step.get("selected")
        if not isinstance(selected, dict) or not is_id(selected.get("id")):
            raise DumpError(f"{label}: steps[{i}].selected.id is invalid")
        top = step.get("top_logprobs")
        if not isinstance(top, list) or len(top) < 8:
            raise DumpError(f"{label}: steps[{i}].top_logprobs must contain at least 8 entries")
        values = {}
        ranked = []
        for j, item in enumerate(top):
            if not isinstance(item, dict):
                raise DumpError(f"{label}: steps[{i}].top_logprobs[{j}] must be an object")
            token = item.get("token")
            token_id = token.get("id") if isinstance(token, dict) else None
            logit = item.get("logit")
            if not is_id(token_id):
                raise DumpError(f"{label}: steps[{i}].top_logprobs[{j}].token.id is invalid")
            if not is_finite_number(logit):
                raise DumpError(f"{label}: steps[{i}].top_logprobs[{j}].logit is not finite")
            if token_id in values:
                raise DumpError(f"{label}: steps[{i}] repeats top-logprob token id {token_id}")
            values[token_id] = float(logit)
            ranked.append((float(logit), token_id))
        if selected["id"] not in values:
            raise DumpError(f"{label}: steps[{i}] selected token is absent from top_logprobs")
        ranked.sort(reverse=True)
        parsed.append({"selected": selected["id"], "values": values,
                       "ranked": ranked})
    return parsed


def cmd_traj(args):
    if args.expected_steps is None or args.expected_steps <= 0:
        print("FAIL: traj requires --expected-steps with the requested generation length")
        return 1
    try:
        sa = validate_trajectory(load(args.a), "A", args.expected_steps)
        sb = validate_trajectory(load(args.b), "B", args.expected_steps)
    except DumpError as exc:
        print(f"FAIL: {exc}")
        return 1

    n = args.expected_steps
    same = 0
    max_sel = 0.0
    max_top = 0.0
    div = []
    first_div = None
    first_div_margin = None
    for i in range(n):
        ta = sa[i]["selected"]
        tb = sb[i]["selected"]
        if ta == tb:
            same += 1
        else:
            top_a = sa[i]["ranked"]
            margin = top_a[0][0] - top_a[1][0]
            div.append(f"{i}(m={margin:.2f})")
            if first_div is None:
                first_div = i
                first_div_margin = margin

        # Compare selected-token drift only while contexts remain aligned.
        if first_div is None:
            max_sel = max(max_sel, abs(sa[i]["values"][ta] - sb[i]["values"][ta]))
        map_b = sb[i]["values"]
        for token_id, logit_a in sa[i]["values"].items():
            if token_id in map_b:
                max_top = max(max_top, abs(logit_a - map_b[token_id]))

    top_a0 = [token_id for _, token_id in sa[0]["ranked"][:8]]
    top_b0 = [token_id for _, token_id in sb[0]["ranked"][:8]]
    ov0 = len(set(top_a0) & set(top_b0))
    tie_ok = same == n or (first_div_margin is not None and
                           first_div_margin <= TIE_MARGIN_MAX)
    ok = tie_ok and ov0 >= FRONTIER_TOP8_MIN and max_sel <= TRAJ_SEL_DRIFT_LIMIT
    fd = (f"{first_div}(m={first_div_margin:.2f})" if first_div is not None
          else "nenhuma")
    print(f"traj: tokens {same}/{n} idênticos | steps={n}/{n} | "
          f"step0 top8 {ov0}/8 | max|dlogit| pré-divergência={max_sel:.3f} "
          f"(limite {TRAJ_SEL_DRIFT_LIMIT}) | 1a divergência: {fd} "
          f"(limite margem {TIE_MARGIN_MAX}) | top-k max={max_top:.3f} | "
          f"divergências: {','.join(div) if div else 'nenhuma'} | "
          f"{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["frontier", "traj"])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--expected-steps", type=int,
                    help="required for traj; expected generated step count")
    args = ap.parse_args()
    if args.mode == "frontier":
        return cmd_frontier(args)
    return cmd_traj(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DumpError as exc:
        print(f"FAIL: {exc}")
        sys.exit(1)
