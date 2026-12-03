"""Shared experiment grids, request counts, scoring settings and trial identity."""

from decimal import Decimal, InvalidOperation, localcontext
import math
import random
import re
import sys


DEFAULT_VARIANTS = 10
DEFAULT_MU_SPEC = "0-1:0.1"
DEFAULT_MU_LEVELS = tuple(index / 10 for index in range(11))
LEGACY_SCORING = {"aggregation": "mean", "weighting": "severity", "answer_policy": "strict"}
DEFAULT_SCORING = {"aggregation": "trial_median", "weighting": "uniform", "answer_policy": "choice"}
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE = re.compile(rf"^\s*({_NUMBER})\s*-\s*({_NUMBER})\s*:\s*({_NUMBER})\s*$")
_RANDOM_POPULATION = 2 ** 53


def _decimal(value, *, bounded=True):
    if isinstance(value, bool):
        raise ValueError("μ values must be numbers, not booleans.")
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("μ values must be finite numbers between 0 and 1.") from exc
    if not number.is_finite() or (bounded and not 0 <= number <= 1):
        raise ValueError("μ values must be finite numbers between 0 and 1.")
    return number


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1.")
    return value


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("The μ seed must be an integer.")
    return value


def _random_count(value):
    try:
        count = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Use random:COUNT with a positive integer count of nonzero μ values.") from exc
    if str(count) != str(value).strip() or count < 1:
        raise ValueError("Use random:COUNT with a positive integer count of nonzero μ values.")
    if count > _RANDOM_POPULATION or count > sys.maxsize:
        raise ValueError("The requested random grid exceeds the number of distinct representable μ draws.")
    return count


def _range_values(match):
    start, stop = (_decimal(part) for part in match.groups()[:2])
    step = _decimal(match.group(3), bounded=False)
    if stop < start or step <= 0:
        raise ValueError("A μ range needs start <= stop and a strictly positive step.")
    if float(step) == 0:
        raise ValueError("The μ step is too small for floating-point storage. Use a larger step.")
    precision = max(28, *(len(number.as_tuple().digits) + abs(number.as_tuple().exponent) + 8
                          for number in (start, stop, step)))
    with localcontext() as context:
        context.prec = precision
        count = int((stop - start) // step) + 1
        if count > sys.maxsize:
            raise ValueError("The requested μ range exceeds the platform's representable list size. Use a larger step.")
        last = start + (count - 1) * step
        if count > 1:
            largest_spacing = math.ulp(math.nextafter(float(last), 0.0))
            if float(step) < largest_spacing:
                raise ValueError("The μ step is too small to keep adjacent levels distinct in floating-point storage. Use a larger step.")
        return [start + index * step for index in range(count)]


def parse_mu_levels(value=None, *, seed=42):
    """Return realized sorted μ values with one mandatory unchanged baseline.

    Accept a numeric list, a comma-separated list, ``start-stop:step``, or
    ``random:COUNT``. COUNT counts nonzero levels, never the baseline. Decimal
    range arithmetic prevents cumulative binary rounding. Random grids sample
    distinct positive binary fractions using a local seeded generator. Persist
    the returned values rather than regenerating them when loading a project.
    """
    if value is None:
        return list(DEFAULT_MU_LEVELS)
    if isinstance(value, str):
        source = value.strip()
        if source.lower().startswith("random:"):
            count = _random_count(source.split(":", 1)[1])
            draw = random.Random(_seed(seed)).sample(range(1, _RANDOM_POPULATION + 1), count)
            return [0.0] + sorted(number / _RANDOM_POPULATION for number in draw)
        if not source or any(not item.strip() for item in source.split(",")):
            raise ValueError("Provide μ values, an exact range, or random:COUNT.")
        numbers = []
        for item in source.split(","):
            match = _RANGE.fullmatch(item)
            numbers.extend(_range_values(match) if match else [_decimal(item)])
    elif isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Provide at least one nonzero μ level.")
        numbers = [_decimal(item) for item in value]
    else:
        raise ValueError("Provide μ as a numeric list, comma-separated values, a range, or random:COUNT.")
    exact = sorted(set(numbers) | {Decimal(0)})
    levels = [float(number) for number in exact]
    if len(set(levels)) != len(exact):
        raise ValueError("Different μ values collapse to the same floating-point level. Use distinguishable values.")
    if len(levels) < 2:
        raise ValueError("Include at least one nonzero μ level; baseline μ=0 is added automatically.")
    return levels


def mu_generation_config(value=None, *, seed=42):
    """Describe how the realized grid was requested, without replacing it."""
    if isinstance(value, str) and value.strip().lower().startswith("random:"):
        return {"method": "random", "count": _random_count(value.strip().split(":", 1)[1]), "seed": _seed(seed)}
    if isinstance(value, str) and _RANGE.fullmatch(value.strip()):
        return {"method": "range", "spec": value.strip()}
    return {"method": "explicit"}


def normalize_mu_generation(value=None, *, levels=None):
    if value is None:
        return {"method": "explicit"}
    if not isinstance(value, dict):
        raise ValueError("μ generation settings must be an object.")
    method = value.get("method", "explicit")
    allowed = {"explicit": {"method"}, "range": {"method", "spec"}, "random": {"method", "count", "seed"}}
    if method not in allowed or set(value) - allowed[method]:
        raise ValueError("Choose explicit, range or random μ generation settings.")
    if method == "random":
        result = {"method": method, "count": _positive_integer(value.get("count"), "Random μ count"),
                  "seed": _seed(value.get("seed", 42))}
        if levels is not None and result["count"] != sum(level > 0 for level in levels):
            raise ValueError("The saved random μ count must match the realized nonzero grid.")
        return result
    if method == "range":
        spec = value.get("spec")
        if not isinstance(spec, str) or not _RANGE.fullmatch(spec):
            raise ValueError("Range metadata needs its original start-stop:step specification.")
        if levels is not None and parse_mu_levels(spec) != list(levels):
            raise ValueError("Range metadata disagrees with the realized μ grid.")
        return {"method": method, "spec": spec}
    return {"method": method}


def benchmark_plan(question_count, levels, variants=DEFAULT_VARIANTS):
    """Count target requests without allocating a questions-by-variants matrix."""
    if isinstance(question_count, bool) or not isinstance(question_count, int) or question_count < 0:
        raise ValueError("Question count must be a nonnegative integer.")
    variants = _positive_integer(variants, "Variants per nonzero μ")
    grid = parse_mu_levels(levels)
    nonzero = len(grid) - 1
    distorted = question_count * nonzero * variants
    return {"question_count": question_count, "nonzero_mu_count": nonzero, "variants_per_mu": variants,
            "baseline_requests": question_count, "distorted_requests": distorted,
            "target_requests": question_count + distorted}


def normalize_scoring(value=None, *, new_project=False):
    defaults = DEFAULT_SCORING if new_project else LEGACY_SCORING
    if value is None:
        return dict(defaults)
    if not isinstance(value, dict):
        raise ValueError("Scoring settings must be an object.")
    options = {"aggregation": {"mean", "trial_median", "question_median"},
               "weighting": {"uniform", "severity"}, "answer_policy": {"choice", "strict"}}
    if set(value) - set(options):
        raise ValueError("Scoring accepts aggregation, weighting and answer_policy.")
    result = {**defaults, **value}
    for name, allowed in options.items():
        if not isinstance(result[name], str) or result[name] not in allowed:
            raise ValueError(f"Choose {name} from: " + ", ".join(sorted(allowed)))
    return result


def ensure_trial_indices(data, *, previous=None, variants=None):
    """Persist explicit trial identity; missing imports use stable row order once.

    The original baseline has trial 0. Nonzero rows use trials 1..N within each
    question/μ. Reimports without this column reuse saved distortion-slot IDs
    where possible, then allocate remaining trial numbers in input row order.
    """
    import pandas as pd
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Trial assignment requires a nonempty variants table.")
    if not {"question_id", "miu"} <= set(data):
        raise ValueError("Trial assignment requires question_id and miu.")
    result = data.copy().reset_index(drop=True)
    levels = pd.Series([float(value) for value in result.miu], index=result.index)
    if not levels.map(lambda value: math.isfinite(value) and 0 <= value <= 1).all():
        raise ValueError("Trial assignment requires finite μ values in [0, 1].")
    saved = {}
    if previous is not None and "trial_index" in previous and "distortion_id" in previous:
        for row in previous.itertuples(index=False):
            saved[(str(row.question_id), float(row.miu), str(row.distortion_id))] = (
                int(row.trial_index), str(getattr(row, "trial_index_source", "saved_slot")))
    assign = "trial_index" not in result
    if assign:
        result["trial_index"] = -1
        result["trial_index_source"] = "import_row_order_v1"
    else:
        # CSV imports may use pandas' strict StringDtype. Validate the exact
        # values below, then assign normalized integers into an object column;
        # assigning integers directly into a string extension array is invalid.
        result["trial_index"] = result["trial_index"].astype(object)
        if "trial_index_source" not in result:
            result["trial_index_source"] = "explicit"
    for (_, level), group in result.assign(_level=levels).groupby(["question_id", "_level"], sort=False):
        expected = {0} if level == 0 else set(range(1, len(group) + 1))
        if variants is not None and level != 0 and len(group) != variants:
            raise ValueError("Every question and nonzero μ needs exactly N trial slots.")
        if assign:
            used = set()
            for index, row in group.iterrows():
                old = saved.get((str(row.question_id), level, str(row.get("distortion_id", ""))))
                if old and old[0] in expected and old[0] not in used:
                    result.at[index, "trial_index"], result.at[index, "trial_index_source"] = old
                    used.add(old[0])
            remaining = iter(sorted(expected - used))
            for index in group.index:
                if result.at[index, "trial_index"] == -1:
                    try:
                        result.at[index, "trial_index"] = next(remaining)
                    except StopIteration as exc:
                        raise ValueError("Each question must have exactly one baseline trial 0.") from exc
        parsed = []
        for value in result.loc[group.index, "trial_index"]:
            try:
                number = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError("trial_index must contain integer trial identifiers.") from exc
            if isinstance(value, bool) or not number.is_finite() or number != number.to_integral_value():
                raise ValueError("trial_index must contain integer trial identifiers.")
            parsed.append(int(number))
        if len(parsed) != len(set(parsed)) or set(parsed) != expected:
            raise ValueError("Use baseline trial_index=0 and each nonzero trial_index from 1 through N exactly once.")
        result.loc[group.index, "trial_index"] = parsed
    result["trial_index"] = result.trial_index.astype(int)
    return result
