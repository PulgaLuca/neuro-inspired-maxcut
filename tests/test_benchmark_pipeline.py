import csv
import json

from experiments.runner import execute_plan, plan_runs
from experiments.summary import summarize_experiment
from config.validation import validate_config


def test_gset_style_comparison_persists_run_and_aggregate_metrics(tmp_path):
    config = {
        "experiment": {
            "name": "tiny_benchmark",
            "seed": 12,
            "repetitions": 2,
            "output": {
                "root": str(tmp_path),
                "save_graph_image": False,
                "save_solution": True,
                "save_logs": True,
            },
        },
        "execution": {"budget_mode": "wall_clock", "time_limit_seconds": 5},
        "benchmark": {
            "references": {
                "complete_n4": {"best_known_cut": 4.0, "target_cut": 4.0}
            }
        },
        "graphs": [
            {
                "name": "complete",
                "type": "erdos_renyi",
                "sizes": [4],
                "density": 1.0,
            }
        ],
        "algorithms": [
            {"name": "local_search", "params": {"max_iterations": 100}}
        ],
        "backends": [{"name": "cpu", "params": {}}],
    }
    assert validate_config(config) == []
    plan = plan_runs(config)
    experiment_dir = tmp_path / "experiment"
    experiment_dir.mkdir()

    counts = execute_plan(config, tmp_path / "config.yaml", experiment_dir, plan)

    assert counts == {"completed": 2, "time_limit": 0, "failed": 0}
    raw_runs = [
        json.loads(line)
        for line in (experiment_dir / "results.jsonl").read_text().splitlines()
    ]
    assert all(row["target_reached"] for row in raw_runs)
    assert all(row["time_to_target_seconds"] is not None for row in raw_runs)
    assert all(row["approximation_ratio"] == 1.0 for row in raw_runs)
    assert all(row["cpu_time_seconds"] is not None for row in raw_runs)
    assert all(row["peak_ram_method"] != "unavailable" for row in raw_runs)
    assert all(row["density"] == 1.0 for row in raw_runs)

    with (experiment_dir / "summary.csv").open(newline="", encoding="utf-8") as stream:
        run_rows = list(csv.DictReader(stream))
    assert "metadata_flip_evaluations" in run_rows[0]
    assert "convergence_iterations" in run_rows[0]

    with (experiment_dir / "aggregates.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        aggregate = next(csv.DictReader(stream))
    assert aggregate["runs"] == "2"
    assert float(aggregate["best_cut_value"]) == 4.0
    assert float(aggregate["success_probability"]) == 1.0
    assert float(aggregate["average_cpu_time_seconds"]) >= 0
    assert float(aggregate["average_peak_ram_bytes"]) > 0

    rebuilt = summarize_experiment(experiment_dir)
    assert len(rebuilt) == 1
    assert rebuilt[0]["runs"] == 2
