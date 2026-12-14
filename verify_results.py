"""Recompute key comparisons from the committed CSV snapshot, with no training."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent / "evidence"


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    runs = rows("run_inventory")
    unique = {r["checkpoint_hash"] for r in runs}
    check(len(runs) == 48 and len(unique) == 42, "run inventory")
    check(all(r["run_status"] == "COMPLETED" for r in runs), "run status")
    print("48 roles / 42 distinct recorded checkpoint hashes")
    for name in ("dense", "E1", "E2", "E3"):
        group = [r for r in runs if r["name"] == name and r["role"] != "matched"]
        check(len(group) == 3 and len({r["seed"] for r in group}) == 3, name)
        acc = [100 * int(r["correct_count"]) / int(r["sample_count"]) for r in group]
        reduction = 100 * (1 - mean(int(r["parameters"]) for r in group) / 545810)
        print(f"{name:5} accuracy {mean(acc):.3f}% (sample SD {stdev(acc):.3f} pp), removed {reduction:.2f}%")
    sol = rows("solver_verification")
    check(len(sol) == 27 and all(abs(float(r["delta"])) <= .001 for r in sol), "solver tolerance")
    noise = {(r["name"], r["seed"], float(r["sigma"])): float(r["accuracy"])
             for r in rows("noise_per_model_seed")}
    for sigma, expected in zip((0, .1, .2, .3), (-.280, .279, 1.309, 3.722)):
        diffs = [100 * (noise["E2_dynamic_feedback", s, sigma] - noise["E2", s, sigma])
                 for s in ("42", "123", "2026")]
        check(round(mean(diffs), 3) == expected and all(d * expected > 0 for d in diffs), "paired noise")
        print(f"E2 Feedback - Entropic, sigma={sigma}: {mean(diffs):+.3f} pp")
    for budget, expected in [("E1", (0, 0)), ("E2", (5, 1))]:
        group = [r for r in rows("feedback_decision_sensitivity") if r["budget"] == budget]
        historical = sum(int(r["changed_ids"]) > 0 for r in group)
        direct = sum(int(r["direct_crossings"]) for r in group) / 2
        check(len(group) == 24 and (historical, direct) == expected, "feedback decisions")
        print(f"{budget}: {historical}/24 historical differences, {direct:g} direct exchanges")
    print("PASS: CSV consistency only. Checkpoint contents and predictions were not replayed.")


if __name__ == "__main__":
    main()
