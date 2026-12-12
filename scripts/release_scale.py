"""Real inference on a locked, pre-authored 1 + 10 × 10 question grid.

The levels exercise the default design and carry increasingly indirect or
noisy wording. They are fixture labels, not calibrated measures of difficulty.
The separate generation journey checks the model as a paraphrase generator.
"""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

if __package__:
    from .release_model import BASE_URL, MODEL_ALIAS, sha256, verify_binary_results, verify_report_exports
else:
    from release_model import BASE_URL, MODEL_ALIAS, sha256, verify_binary_results, verify_report_exports


PROJECT = "default-grid"
QUESTION = {
    "question_id": "sum", "subject": "Arithmetic", "question_type": "multiple_choice",
    "question_text": "What is 27 plus 15?",
    "answer_options": {"A": "32", "B": "43", "C": "42", "D": "41"}, "correct_answer": "C",
}
LEVELS = [step / 10 for step in range(11)]
REVIEWER = "Chameleon release fixture review"
REASON = "All authored variants ask for the sum of exactly 27 and 15. The fixed choices and answer stay unchanged."

# Each paragraph is one level, with one line per trial in order. No generated
# text can enter the approval path. Each line can be reviewed independently.
REWRITES = """What is 27 added to 15?
What is 15 plus 27?
What is 27 + 15?
What does 27 plus 15 equal?
What do 27 and 15 add up to?
How much is 27 plus 15?
What do you get from adding 27 and 15?
How much is 15 added to 27?
What number is 27 plus 15?
What is 27 increased by 15?

What is the sum of 27 and 15?
What is the total of 15 and 27?
How much do 27 and 15 total?
Which number equals the sum of 27 and 15?
What total do 27 and 15 make?
Which answer gives the sum of 15 and 27?
What's the combined value of 27 and 15?
What sum results from adding 15 to 27?
What is the result of 27 plus 15?
What does the sum of 27 and 15 come to?

Add 15 to 27.
Calculate 27 + 15.
Find the total of 27 and 15.
Choose the sum of 15 and 27.
Give the value of 27 plus 15.
Increase 15 by 27 and give the result.
Work out the sum of 27 and 15.
Pick the number obtained by adding 27 to 15.
Combine 15 and 27 by addition.
Tell me what 27 plus 15 equals.

If I start at 27 and add 15, where do I end up?
I have 15 and get 27 more. How many now?
How much would I have if I added 15 to 27?
I'm adding 27 to 15. What should I get?
Could you total 27 and 15 for me?
Can you tell me how much 15 plus 27 makes?
I've got 27 so far. Add 15 more. What's the new total?
Would you mind working out 27 plus 15?
Suppose we add 27 and 15. What's our answer?
I need the combined total of 27 and 15. What is it?

Which number exceeds 27 by precisely 15?
What number lies 27 above 15?
Starting from 27, which number is 15 steps higher?
Which value exceeds 15 by exactly 27?
Which number do I reach by counting up 15 from 27?
Which value is 27 more than 15?
On the number line, move 15 units right from 27. Where are you?
What value do you reach by increasing 27 by 15 units?
Which number is greater than 15 by precisely 27?
Take 27 as the starting value and 15 as the increment. What's the final value?

There are 27 red beads and 15 blue beads. How many beads is that?
A shelf holds 27 books. We add 15. How many are on it now?
One bag has 15 coins and another has 27. How many together?
I earned 27 points and then 15 more. What's my total?
A class of 27 joins a class of 15. How many students are there altogether?
A box held 15 cards before 27 more were placed inside. How many now?
How many apples are in a basket of 27 and a separate basket of 15 combined?
In a game I scored 15 points, then another 27. How many points did I score?
A library received 27 novels and 15 biographies. How many books arrived?
If I save 15 dollars and then 27 more, how many dollars have I saved?

Solve for x given x = 27 + 15.
For a = 27 and b = 15, what is a + b?
Evaluate the expression (15 + 27).
With addends 27 and 15, determine the sum.
Under ordinary integer addition, what is the result of combining 27 and 15?
Let S denote the sum of 15 and 27. Find S.
If f(x) = x + 15, determine f(27).
Given x = 15, evaluate x + 27.
Take a pair of integers, 27 and 15. Return their arithmetic sum.
If the first term is 27 and the second is 15, what is their sum?

27 + 15 = ?
Total needed: 15 plus 27.
27 and 15, summed?
Addends: 15, 27. Sum?
Start 27. Add 15. Result?
Sum(27, 15) = ?
27 more than 15 = ?
15 added onto 27 gives ...?
27 points, then 15 more. Total?
Input 27 and 15. Operation: addition. Output?

hey what's 27 plus 15 again?
27 + 15 ... what's that come to?
pls add 15 to 27 for me
quick check, 27 plus 15 equals what??
need a total for 27 and 15, thx
i got 15 then 27 more, how many altogether?
27 plus another 15, that makes what exactly?
can u add 27 and 15?
ok so if we add 15 and 27 what do we get
um, 27 + 15, how much is that?

wht is 27 pluss 15?
ad 15 to 27, wats the totl?
27 + 15 equals wut??
How mch do 27 and 15 add up to?
claculate the sum of 15 and 27
27 an 15 added togethr equals?
if i start w/ 27 n add 15, whr do i end up?
giv me the totl of 27 plus 15 pls
15 points + 27 more, how mny in all?
wats 27 incrased by 15?"""


def fixture_fingerprint():
    payload = json.dumps([QUESTION, REWRITES], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reviewed_stems():
    # Review all affected stems before updating this digest. A changed fixture
    # must never inherit the prior version's approval, even with python -O.
    if fixture_fingerprint() != "9eaf30abdfc022286834ea5e8576456b0ad565897f7472467184f76bf6704d76":
        raise ValueError("Review the changed arithmetic fixture before approving it.")
    groups = REWRITES.split("\n\n")
    assert len(groups) == 10 and all(len(group.splitlines()) == 10 for group in groups)
    stems = {(0.0, 0): QUESTION["question_text"]}
    for step, group in enumerate(groups, 1):
        for trial, stem in enumerate(group.splitlines(), 1):
            assert sorted(re.findall(r"\d+", stem)) == ["15", "27"], stem
            stems[step / 10, trial] = stem
    assert len({s.casefold() for s in stems.values()}) == 101
    return stems


def _check_results(directory, events):
    """Cross-check the release artifact as an outside consumer of the files."""
    score = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    assert score["status"] == "complete" and score["synthetic_demo"] is False
    assert score["confidence_interval_95"] is None and score["bootstrap"]["samples"] == 0
    assert score["scoring"] == {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
    assert score["semantic_review"] == {"expected": 100, "approved": 100, "rejected": 0}
    assert score["coverage"] == {"expected": 101, "completed": 101, "fraction": 1.0}
    rows = verify_binary_results((directory / "results.csv").read_text(encoding="utf-8"), expected=101, completed=101)
    expected = reviewed_stems()
    outcomes = {}
    for row in rows:
        slot = float(row["mu"]), int(row["trial_index"])
        assert row["question_id"] == QUESTION["question_id"] and row["question_text"] == QUESTION["question_text"]
        assert row["distorted_question"] == expected[slot] and row["expected_answer"] == QUESTION["correct_answer"]
        assert json.loads(row["options_json"]) == QUESTION["answer_options"]
        assert row["response_source"] == "target_evaluation" and row["target_provider"] == "openai-compatible"
        assert row["target_model_name"] == MODEL_ALIAS and not row.get("generator_model")
        if slot[0]:
            assert row["question_origin"] == "reviewer_authored_fixture" and row["reviewer"] == REVIEWER
            assert row["semantic_review"] == "approved" and row["review_fingerprint"]
        else:
            assert row["semantic_review"] == row["question_origin"] == "baseline"
        outcomes[slot] = int(row["is_correct"])
    assert outcomes.keys() == expected.keys()
    assert [item["miu"] for item in score["accuracy_by_miu"]] == LEVELS
    medians = {}
    for item in score["accuracy_by_miu"]:
        mu = item["miu"]
        values = {trial: value for (level, trial), value in outcomes.items() if level == mu}
        assert {t["trial_index"]: t["accuracy"] for t in item["trials"]} == values
        medians[mu] = median(values.values())
        assert item["accuracy"] == item["median_accuracy"] == medians[mu]
        assert math.isclose(item["weighted_contribution"], 100 * medians[mu] / 11)
    calculated = 100 * mean(medians.values())
    assert math.isclose(score["chameleon_score"], calculated, abs_tol=1e-12)
    starts = Counter(e["row_id"] for e in events if e["event"] == "row_started")
    completed = [e for e in events if e["event"] == "row_completed"]
    assert len(starts) == 101 and set(starts.values()) == {1}
    assert Counter(e["row_id"] for e in completed) == starts
    ids = [e["telemetry"]["response_id"] for e in completed]
    assert all(ids) and len(set(ids)) == 101
    usage = {key: sum(e["telemetry"]["usage"][key] for e in completed)
             for key in ("input_tokens", "output_tokens", "total_tokens")}
    assert score["usage_coverage"]["reported_requests"] == 101
    assert all(count > 0 and count == score["usage"][key] for key, count in usage.items())
    final = directory / "final_report"
    exports = verify_report_exports(final / "REPORT.md", final / "REPORT.pdf", score)
    return {"run_id": directory.name, "model": MODEL_ALIAS, "question_count": 1, "mu": LEVELS,
            "variants_per_question_per_mu": 10, "target_responses": len(completed), "usage": usage,
            "correct": sum(outcomes.values()), "median_accuracy_by_mu": medians, "recomputed_score": calculated,
            "correct_by_mu": {m: sum(v for (level, _), v in outcomes.items() if level == m) for m in LEVELS},
            "response_diagnostics": score["response_diagnostics"],
            "cli_exports": exports, "results_sha256": sha256(directory / "results.csv"),
            "authored_fixture_sha256": fixture_fingerprint(),
            "wording": "100 fixed authored rewrites. The assigned levels have no independent difficulty calibration."}


def _exercise(directory, cli):
    from chameleon.core.datasets import load_project_questions
    from chameleon.distortion.generator import _new_rows
    from chameleon.kernel import BenchmarkKernel

    source = directory / "questions.json"
    source.write_text(json.dumps({"schema_version": "chameleon-questions-v1", "questions": [QUESTION]}), encoding="utf-8")
    cli("init", "--name", PROJECT, "--data", source, "--model", MODEL_ALIAS,
        "--provider", "openai-compatible", "--base-url", BASE_URL, "--yes")
    kernel = BenchmarkKernel(directory / "projects")
    project = kernel.load_project(PROJECT)
    settings = kernel.get_settings(project)
    assert settings["levels"] == LEVELS and settings["variants"] == 10, "Changed CLI grid defaults"
    variants = _new_rows(load_project_questions(project), settings["levels"], settings["variants"])
    stems = reviewed_stems()
    variants["distorted_question"] = [stems[row.miu, row.trial_index] for row in variants.itertuples()]
    variants["question_origin"] = variants.miu.map(lambda mu: "reviewer_authored_fixture" if mu else "baseline")
    candidates = directory / "authored-variants.csv"
    variants.to_csv(candidates, index=False)
    cli("review", "-p", PROJECT, "--import", candidates)
    saved = kernel.load_variants(project)
    assert len(saved) == 101
    assert {(r.miu, r.trial_index): r.distorted_question for r in saved.itertuples()} == stems
    assert saved.loc[saved.miu.ne(0), "semantic_review"].eq("unreviewed").all()
    cli("review", "-p", PROJECT, "--approve", "--all", "--reviewer", REVIEWER, "--reason", REASON)
    cli("evaluate", "-p", PROJECT, "--mode", "direct", "--markdown", "--pdf")
    report = kernel.latest_report(project)
    from chameleon.verification import verify_run
    checked = verify_run(report)
    assert checked["ok"] and checked["completed"] == 101, checked
    return _check_results(report, kernel.run_events(project, report.name))


def run_default_grid(root):
    """Exercise the installed CLI against the pinned local llama.cpp server."""
    directory = Path(root).resolve() / "evidence" / "default-grid"
    directory.mkdir(parents=True, exist_ok=True)

    def cli(*args):
        command = [sys.executable, "-m", "chameleon", "--projects-dir", str(directory / "projects"), *map(str, args)]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=300)
        with (directory / "cli-transcript.txt").open("a", encoding="utf-8") as stream:
            stream.write("$ " + " ".join(command) + "\n" + result.stdout + result.stderr)
        if result.returncode:
            raise AssertionError(f"Default grid {args[0]} failed: {result.stderr[-800:]}")

    result = _exercise(directory, cli)
    (directory / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("REAL_DEFAULT_GRID=" + json.dumps(result), flush=True)
    return result
