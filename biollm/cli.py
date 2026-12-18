# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Command-line interface. Every model-calling step resumes from its output file."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from pathlib import Path

from . import curriculum, data, judges, qa, references, scoring, spec
from .files import read_json, read_jsonl, write_json, write_jsonl
from .llm import check_credentials, complete, fingerprint, load_config, model_spec, run_jsonl


def _cases(path: Path) -> dict[str, dict]:
    """Cases by ID from a file written by cases."""
    rows = read_jsonl(path)
    if not all("id" in c and "prompt" in c for c in rows):
        raise SystemExit(f"{path} is not a cases file")
    cases = {c["id"]: c for c in rows}
    if len(cases) != len(rows):
        raise SystemExit(f"{path}: duplicate case IDs")
    return cases


def _warn(message: str) -> None:
    """Print a warning to stderr."""
    print(f"warning: {message}", file=sys.stderr)


def _answers(paths: list[Path], cases: dict[str, dict]) -> list[dict]:
    """Answers for the cases; failed answers are kept with ``failed`` set so that they score zero."""
    rows = [r for p in paths for r in read_jsonl(p)]
    failed = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    if not all("case" in r and "response" in r for r in rows):
        raise SystemExit("--answers must be files written by answer")
    usable = [{**r, "response": None, "failed": True} for r in failed if "case" in r and "model" in r]
    if len(usable) < len(failed):
        _warn(f"{len(failed) - len(usable)} failed answers name no case or model and are ignored")
    rows = [r for r in rows + usable if r["case"] in cases]
    if any(r.get("failed") for r in rows):
        _warn(f"{sum(bool(r.get('failed')) for r in rows)} answers failed and score zero; rerun answer to retry them")
    if not rows:
        raise SystemExit("no answers match the cases")
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("the same answer appears in more than one --answers file")
    return rows


def _flat_list(groups) -> list:
    """Items and lists of items flattened into one list."""
    return [x for group in groups for x in (group if isinstance(group, list) else [group])]


def _distinct(out: Path, *inputs) -> None:
    """Refuse an output path that is also an input."""
    if out.resolve() in [Path(p).resolve() for p in _flat_list(inputs) if p]:
        raise SystemExit(f"--out {out} is also an input")


def _specs(*models) -> list:
    """Model definitions for fingerprints; also stops early when an API key is missing."""
    flat = _flat_list(models)
    check_credentials(*flat)
    return [model_spec(m) for m in flat]


def _held_out(paths: list[Path] | None) -> set[tuple[str, int]]:
    """The (dataset, user) pairs of the cases in ``paths``."""
    return {(c["source"], c["user"]) for p in paths or [] for c in read_jsonl(p)}


def _next_item(cases: dict[str, dict]) -> None:
    """Refuse cases that are not next-item cases."""
    if any(c["task"] != spec.NEXT_TASK for c in cases.values()):
        raise SystemExit(f"caption pools and ranking need next-item cases (cases --task {spec.NEXT_TASK})")


def _missing(answers: list[dict], built: dict, what: str) -> None:
    """Warn about answered cases without a usable reference or pool; they score zero."""
    missing = sorted({x["case"] for x in answers} - set(built))
    if missing:
        _warn(
            f"{len(missing)} answered cases have no {what} (failed or not built; first: {missing[0]}); "
            f"they score zero until it is built"
        )


DISTILLATION_BLOCKED_PROVIDERS = ("openai", "anthropic", "gemini")
DISTILLATION_BLOCKED_TOOLS = ("claude", "codex", "gemini")


def _open_teacher(model):
    """Refuse a teacher that would distill training data from OpenAI, Anthropic or Google models."""
    words = " ".join(model.command or []).split() if model.provider == "command" else []
    tools = sorted({Path(w.strip("'\"")).name for w in words} & set(DISTILLATION_BLOCKED_TOOLS))
    if model.provider in DISTILLATION_BLOCKED_PROVIDERS or tools:
        named = f" ({', '.join(tools)})" if tools else ""
        raise SystemExit(
            f"teacher '{model.name}' uses {model.provider}{named}: "
            "training data is not distilled from OpenAI, Anthropic or Google models; configure an open-weights teacher"
        )
    return model


def _config(path: Path):
    """Models and a lookup that names the missing model or role instead of failing with KeyError."""
    models, roles = load_config(path)

    def get(role: str | None = None, name: str | None = None):
        if role is not None:
            if role not in roles:
                raise SystemExit(f"{path}: no '{role}' role")
            value = roles[role]
            return [models[n] for n in value] if isinstance(value, list) else models[value]
        if name not in models:
            raise SystemExit(f"{path}: no model named '{name}' (defined: {', '.join(models)})")
        return models[name]

    return get


def cmd_download(a):
    data.download(a.dataset, a.root, a.users)


# Task aliases that do not depend on the task names in the specification.
ALIASES = {"main": spec.MAIN_TASK, "next_item": spec.NEXT_TASK}


def cmd_cases(a):
    exclude = _held_out(a.exclude)
    cases = data.build_cases(ALIASES.get(a.task, a.task), a.source, a.root, a.users, a.out, a.skip, exclude)
    print(f"{len(cases)} cases -> {a.out}")


def cmd_qa_cases(a):
    try:
        import datasets  # noqa: F401
    except ImportError:
        raise SystemExit("qa-cases needs the qa extra: pip install -e '.[qa]'") from None
    qa.build(a.out, a.seed)


def cmd_answer(a):
    _distinct(a.out, a.cases)
    model = _config(a.config)(name=a.model)
    items = [
        {"id": f"{model.name}:{c['id']}", "case": c["id"], "model": model.name, "prompt": c["prompt"]}
        for c in _cases(a.cases).values()
    ]
    run_jsonl(
        items,
        # A candidate's answer cut off at its token limit is still its answer.
        lambda i: {"case": i["case"], "model": model.name, "response": complete(model, i["prompt"], cut_off_ok=True)},
        a.out,
        a.workers,
        salt=_specs(model),
        keep=("case", "model"),
    )


def cmd_references(a):
    _distinct(a.out, a.cases)
    get = _config(a.config)
    writers = get("writers")
    cases = list(_cases(a.cases).values())
    if a.pool:
        _next_item({c["id"]: c for c in cases})
        rows = run_jsonl(cases, lambda c: references.build_pool(c, writers), a.out, a.workers, salt=_specs(writers))
        short = [r for r in rows if r.get("short")]
        if short:
            _warn(
                f"{len(short)} of {len(rows)} caption pools have fewer than {references.POOL_SIZE} captions; "
                f"those predictions are ranked among the captions available"
            )
    else:
        checker, auditor = get("checker"), get("auditor")
        rows = run_jsonl(
            cases,
            lambda c: references.build_reference(c, writers, checker, auditor),
            a.out,
            a.workers,
            salt=_specs(writers, checker, auditor),
        )
        empty = sum(not r["claims"] for r in rows)
        unparsed = sum(bool(r.get("failed_writers")) for r in rows)
        if empty or unparsed:
            _warn(
                f"{empty} references are empty (those cases score zero); "
                f"{unparsed} had a writer reply that never parsed"
            )


def cmd_judge(a):
    _distinct(a.out, a.cases, a.answers, a.references)
    get = _config(a.config)
    cases = _cases(a.cases)
    refs = {r["id"]: r for r in read_jsonl(a.references) if "error" not in r}
    if not all(isinstance(r.get("claims"), list) for r in refs.values()):
        raise SystemExit(f"{a.references} is not a references file from references (without --pool)")
    panel, chair, extractor = get("judges"), get("chair"), get("extractor")

    def work(answer):
        case, reference = cases[answer["case"]], refs.get(answer["case"])
        claims_ref = reference["claims"] if reference else []
        row = {
            "case": case["id"],
            "model": answer["model"],
            "task": case["task"],
            "source": case["source"],
            "reference_count": len(claims_ref),
            "answer": fingerprint(answer["response"]),
            "instruction": fingerprint(data.task_instruction(case)),
        }
        if reference is None:
            row["reference_missing"] = True
        if answer.get("failed"):
            return {**row, "claims": None, "claim_spans": [], "edges": [], "answer_failed": True}
        claims, spans, checks = (
            judges.candidate_claims(case, answer["response"], extractor) if claims_ref else (None, [], [])
        )
        row.update(claims=claims, claim_spans=spans)
        if not claims:
            return {**row, "edges": []}
        # Units that break the taxonomy or count rules count toward precision but are not matched.
        creditable = [i for i, ok in enumerate(checks, 1) if ok]
        if len(creditable) < len(claims):
            row["unmatched"] = [i for i, ok in enumerate(checks, 1) if not ok]
        if not creditable:
            return {**row, "edges": []}
        mapping = judges.map_claims(case, [claims[i - 1] for i in creditable], claims_ref, panel, chair)
        remap = dict(enumerate(creditable, 1))
        for key in ("edges", "disputed"):
            mapping[key] = [(remap[c], r, rel) for c, r, rel in mapping[key]]
        mapping["judges"] = [[(remap[c], r, rel) for c, r, rel in edges] for edges in mapping["judges"]]
        texts = {r["id"]: r["text"] for r in claims_ref}
        mapping["edges"] = judges.agreeing_edges(case, claims, texts, mapping["edges"])
        units = judges.answer_units(case, answer["response"]) or []
        if units and judges.unit_level(case, units[0]):
            row["claim_levels"] = [judges.unit_level(case, u) for u in units]
            row["reference_levels"] = {r: judges.reference_level(case, t) for r, t in texts.items()}
        if units and any(u.get("records") for u in units):
            row["claim_records"] = [u.get("records", []) for u in units]
        if units and any("rank" in u["context"] for u in units):
            row["claim_ranks"] = [u["context"].get("rank") for u in units]
        if judges.is_structured(case):
            row["reference_texts"] = texts
        return {**row, **mapping}

    answers = _answers(a.answers, cases)
    _missing(answers, refs, "reference")
    items = [
        {
            **x,
            "task": cases[x["case"]]["task"],
            "source": cases[x["case"]]["source"],
            "instruction": data.task_instruction(cases[x["case"]]),
            "reference": fingerprint(refs[x["case"]]["claims"] if x["case"] in refs else None),
        }
        for x in answers
    ]
    salt = [_specs(panel, chair, extractor), judges.EXTRACT]
    run_jsonl(items, work, a.out, a.workers, salt=salt, keep=("case", "model", "task", "source"))


def cmd_support(a):
    _distinct(a.out, a.cases, a.answers, a.claims)
    get = _config(a.config)
    cases = _cases(a.cases)
    judge, extractor = get("support_judge"), get("extractor")
    # Reuse claims only from judged rows of the same answer text and the same task instruction.
    claimed = {
        (r["id"], r.get("answer"), r.get("instruction")): r["claims"]
        for p in a.claims or []
        for r in read_jsonl(p)
        if r.get("claims")
    }

    def work(answer):
        case = cases[answer["case"]]
        row = {"case": case["id"], "model": answer["model"]}
        if answer.get("failed"):
            return {**row, "judgments": [], "answer_failed": True}
        claims = answer["claims"]
        if claims is None:
            claims = judges.support_claims(case, answer["response"], extractor)
        judgments = judges.judge_support(case, claims or [], judge)
        if judgments is None:
            return {**row, "judgments": [], "support_failed": True}
        return {**row, "judgments": judgments}

    def reusable(answer):
        """Judged claims for the answer; tasks with reasoning fields send the reasoning to the judge instead."""
        case = cases[answer["case"]]
        if judges.has_reasoning(case):
            return None
        return claimed.get((answer["id"], fingerprint(answer["response"]), fingerprint(data.task_instruction(case))))

    items = [{**x, "input": fingerprint(cases[x["case"]]), "claims": reusable(x)} for x in _answers(a.answers, cases)]
    run_jsonl(items, work, a.out, a.workers, salt=[_specs(judge, extractor), judges.EXTRACT], keep=("case", "model"))


def cmd_rank(a):
    _distinct(a.out, a.cases, a.answers, a.pools)
    cases, ranker = _cases(a.cases), _config(a.config)("ranker")
    _next_item(cases)
    pools = {r["id"]: r.get("captions") for r in read_jsonl(a.pools) if "error" not in r}
    if not all(isinstance(p, list) for p in pools.values()):
        raise SystemExit(f"{a.pools} is not a caption-pool file from references --pool")

    def work(answer):
        case = cases[answer["case"]]
        row = {"case": case["id"], "model": answer["model"]}
        if case["id"] not in pools:
            return {**row, "rank": answer["options"], "options": answer["options"], "pool_missing": True}
        if answer.get("failed"):
            return {**row, "rank": answer["options"], "options": answer["options"], "answer_failed": True}
        prediction = " ".join(judges.prediction(case, answer["response"]).split())
        return {**row, **judges.rank_prediction(case, prediction, pools[case["id"]], ranker)}

    answers = _answers(a.answers, cases)
    _missing(answers, pools, "caption pool")
    short = sum(len(pools[c]) < references.POOL_SIZE for c in {x["case"] for x in answers} & set(pools))
    if short:
        _warn(f"{short} answered cases have a short caption pool; their rank scores use the pool's actual size")
    items = [
        {
            **x,
            "pool": fingerprint(pools.get(x["case"])),
            # The whole case (history and evidence) is part of the work key, so a changed case is ranked again.
            "input": fingerprint(cases[x["case"]]),
            "options": len(pools.get(x["case"], [None] * references.POOL_SIZE)) + 1,
        }
        for x in answers
    ]
    run_jsonl(items, work, a.out, a.workers, salt=_specs(ranker), keep=("case", "model", "options"))


def cmd_grade_qa(a):
    _distinct(a.out, a.answers)
    files = sorted(a.cases.glob("*.jsonl")) if a.cases.is_dir() else []
    if not files:
        raise SystemExit(f"{a.cases} is not a folder of question-answering cases from qa-cases")
    cases = {c["id"]: c for p in files for c in read_jsonl(p)}
    rows = [
        {"id": r["id"], "model": r["model"], **qa.grade(cases[r["case"]], r["response"] or "")}
        for r in _answers(a.answers, cases)
    ]
    write_json(a.out, rows)


# Fields a failed row needs to be scored as zero, and the values that score it so.
ZERO_ROWS = {
    "interest": (("model", "case", "task", "source"), {"claims": None, "reference_count": 0, "edges": []}),
    "curriculum": (("model", "case", "task"), {"claims": None, "reference_count": 0, "edges": []}),
    "support": (("model", "case"), {"judgments": []}),
    "rank": (("model", "case", "options"), {}),
    "qa": (("model", "suite"), {"correct": False, "parsed": False}),
}
ZERO_FLAGS = ("answer_failed", "reference_missing", "support_failed", "pool_missing", "failed")

SCORE_FIELDS = {
    "interest": ("claims", "reference_count", "edges", "source", "task"),
    "curriculum": ("claims", "reference_count", "edges", "task"),
    "support": ("judgments",),
    "rank": ("rank", "options"),
    "qa": ("suite", "correct", "parsed"),
}


def _flat(row: dict, prefix: str = "") -> dict:
    """A table cell with nested fields flattened to dotted column names."""
    out = {}
    for key, value in row.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def cmd_score(a):
    _distinct(a.out, a.input)
    rows, failed = [], []
    for path in a.input:
        loaded = read_jsonl(path) if path.suffix == ".jsonl" else read_json(path)
        if not isinstance(loaded, list) or not all(isinstance(r, dict) for r in loaded):
            raise SystemExit(f"{path} is not a list of rows")
        rows.extend(r for r in loaded if "error" not in r)
        failed.extend(r for r in loaded if "error" in r)
    needed, zero = ZERO_ROWS[a.metric]
    scorable = [r for r in failed if all(k in r for k in needed)]
    rows.extend({**r, **zero, **({"rank": r["options"]} if a.metric == "rank" else {})} for r in scorable)
    if failed:
        left_out = len(failed) - len(scorable)
        note = f" and {left_out} without case details are left out" if left_out else ""
        _warn(f"{len(failed)} input rows are failed steps; {len(scorable)} score zero{note}")
    flagged = sum(any(r.get(f) for f in ZERO_FLAGS) for r in rows)
    if flagged:
        _warn(f"{flagged} rows score zero because an answer, reference, pool or judgment failed or is missing")
    if not rows:
        raise SystemExit("no scorable rows in --input")
    if not all("model" in r for r in rows):
        raise SystemExit("--input must hold rows written by judge, support, rank or grade-qa")
    missing = [f for f in SCORE_FIELDS[a.metric] if any(f not in r for r in rows)]
    if missing:
        raise SystemExit(f"rows lack {', '.join(missing)}; is --input the right file for '{a.metric}'?")
    try:
        scoring.unique_rows(rows)
    except ValueError as error:
        raise SystemExit(f"duplicate input rows: {error}") from None
    if a.reference_model and a.metric != "curriculum":
        raise SystemExit("--reference-model applies to the curriculum metric")
    if a.reference_model and a.reference_model not in {r["model"] for r in rows}:
        raise SystemExit(f"--reference-model {a.reference_model} has no rows in the input")
    table = {
        "interest": scoring.interest_table,
        "support": scoring.support_table,
        "rank": scoring.rank_table,
        "qa": scoring.qa_table,
        "curriculum": lambda r: scoring.curriculum_table(r, a.reference_model),
    }[a.metric](rows)
    write_json(a.out, table)
    flat = [_flat(row) for row in table]
    columns = list(dict.fromkeys(k for row in flat for k in row))
    writer = csv.writer(sys.stdout)
    writer.writerow(columns)
    for row in flat:
        writer.writerow(f"{row[c]:.3f}" if isinstance(row.get(c), float) else row.get(c, "") for c in columns)


def cmd_templates(a):
    teacher = _open_teacher(_config(a.config)("teacher"))
    curriculum.write_templates(teacher, a.out, a.workers, salt=_specs(teacher))


def cmd_examples(a):
    if not a.single_task and not a.templates:
        raise SystemExit("--templates is required unless --single-task is given")
    if a.single_task and a.main_extra:
        raise SystemExit("--main-extra applies to the mixture, not to --single-task")
    if min(a.per_interface, a.main_extra, a.single_task) < 0:
        raise SystemExit("--per-interface, --main-extra and --single-task cannot be negative")
    _distinct(a.out, a.templates, a.exclude or [])
    exclude = _held_out(a.exclude)
    rows = curriculum.build_examples(a.root, a.templates, exclude, a.per_interface, a.main_extra, a.single_task, a.seed)
    write_jsonl(a.out, rows)
    print(f"{len(rows)} prompts -> {a.out}")


def cmd_targets(a):
    _distinct(a.out, a.examples)
    _distinct(a.train, a.examples, a.out)
    # The teacher writes every target at temperature zero, whatever the configuration says.
    teacher = dataclasses.replace(_open_teacher(_config(a.config)("teacher")), temperature=0.0)
    rows = curriculum.generate(teacher, read_jsonl(a.examples), a.out, a.workers, salt=_specs(teacher))
    written = curriculum.export(rows, a.train, a.size)
    print(f"{written} training pairs -> {a.train}")


def cmd_train(a):
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        from .training import train
    except ImportError:
        raise SystemExit("training needs the train extra: pip install -e '.[train]'") from None
    train(a.data, a.config, a.out)


def main(argv: list[str] | None = None) -> int:
    """Run one ``biollm`` command."""
    parser = argparse.ArgumentParser(prog="biollm")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, func, help):
        p = sub.add_parser(name, help=help)
        p.set_defaults(func=func)
        return p

    def models(p, workers=True):
        p.add_argument("--config", type=Path, required=True, help="model and role configuration (configs/models.json)")
        if workers:
            p.add_argument("--workers", type=int, default=8, help="parallel model calls")

    p = command("download", cmd_download, "download a public dataset")
    p.add_argument("dataset", choices=["gistbench", "kuairec", "personamem"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--users", type=int, default=1000, help="PersonaMem-v3 user IDs to try")

    p = command("cases", cmd_cases, "build evaluation cases")
    p.add_argument(
        "--task",
        required=True,
        choices=["main", "next_item", "curriculum", *spec.TASKS],
        help="a task, main (Interest Prediction), next_item, or curriculum (every other family)",
    )
    p.add_argument(
        "--source",
        choices=["gistbench", "kuairec", "personamem"],
        help="dataset (default: the task's first listed source; curriculum families use their own)",
    )
    p.add_argument("--users", type=int, default=100, help="users per task")
    p.add_argument("--skip", type=int, default=0, help="skip the first eligible users (for validation cases)")
    p.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        help="case files whose users, and users in other datasets whose histories are drawn from theirs, are left out",
    )
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)

    p = command("qa-cases", cmd_qa_cases, "build general question-answering cases")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)

    p = command("answer", cmd_answer, "answer cases with one model")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--model", required=True, help="a model name defined in --config")
    p.add_argument("--out", type=Path, required=True)
    models(p)

    p = command("references", cmd_references, "build candidate-blind references")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--pool", action="store_true", help="write next-item caption pools instead of claims")
    p.add_argument("--out", type=Path, required=True)
    models(p)

    p = command("judge", cmd_judge, "map answer claims to reference claims")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--answers", type=Path, nargs="+", required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    models(p)

    p = command("support", cmd_support, "judge whether answer claims are supported by the evidence")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--answers", type=Path, nargs="+", required=True)
    p.add_argument("--claims", type=Path, nargs="*", help="judge outputs whose extracted claims to reuse")
    p.add_argument("--out", type=Path, required=True)
    models(p)

    p = command("rank", cmd_rank, "rank next-item predictions among reference captions")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--answers", type=Path, nargs="+", required=True)
    p.add_argument("--pools", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    models(p)

    p = command("grade-qa", cmd_grade_qa, "grade question-answering answers")
    p.add_argument("--cases", type=Path, required=True, help="folder written by qa-cases")
    p.add_argument("--answers", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)

    p = command("score", cmd_score, "aggregate judged rows into a results table")
    p.add_argument("metric", choices=["interest", "curriculum", "support", "rank", "qa"])
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--reference-model", help="report paired differences against this model (curriculum)")
    p.add_argument("--out", type=Path, required=True)

    p = command("templates", cmd_templates, "teacher-written template for every task interface")
    p.add_argument("--out", type=Path, required=True)
    models(p)

    p = command("examples", cmd_examples, "fill templates with sampled users")
    p.add_argument("--templates", type=Path, help="required unless --single-task")
    p.add_argument("--exclude", type=Path, nargs="*", help="case files whose users are held out")
    p.add_argument("--per-interface", type=int, default=50, help="users per interface (0 for none)")
    p.add_argument("--main-extra", type=int, default=0, help="extra Interest Prediction prompts")
    p.add_argument("--single-task", type=int, default=0, help="only this many Interest Prediction prompts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)

    p = command("targets", cmd_targets, "teacher targets for filled prompts")
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="resumable teacher outputs")
    p.add_argument("--train", type=Path, required=True, help="training pairs")
    p.add_argument("--size", type=int, help="write exactly this many pairs (the first with nonempty targets)")
    models(p)

    p = command("train", cmd_train, "supervised fine-tuning")
    p.add_argument("--data", type=Path, required=True, help="training pairs written by targets")
    p.add_argument("--config", type=Path, required=True, help="training configuration (configs/train.json)")
    p.add_argument("--out", type=Path, required=True, help="checkpoint folder")

    args = parser.parse_args(argv)
    args.func(args)
    return 0
