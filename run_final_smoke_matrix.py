"""Execute the stage-1 smoke matrix against the frozen final protocol."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ORDER = "1,6,2,3,5,4,7,8"


def _run(case_id: str, command: list[str], output: Path, results: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "stdout.log"
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    results.append(
        {
            "id": case_id,
            "command": command,
            "returncode": completed.returncode,
            "elapsed_s": time.time() - started,
            "log": str(log_path),
        }
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{case_id} failed; see {log_path}")


def _continuous_command(
    script: str,
    *,
    level: str = "low",
    steps: int = 20,
    algorithm: str | None = None,
    teacher: str = "mapguide",
    guide_prob: float | None = None,
    output: str,
    device: str = "cpu",
    extra: tuple[str, ...] = (),
) -> list[str]:
    command = [
        sys.executable,
        script,
        "--protocol_mode",
        "final",
        "--data_level",
        level,
        "--total_steps",
        str(steps),
        "--outage_max_s",
        "5",
        "--qos_enforcement",
        "continue",
        "--seed",
        "1",
        "--eval_interval",
        "1",
        "--order",
        ORDER,
        "--teacher",
        teacher,
        "--device",
        device,
        "--output_root",
        output,
    ]
    if algorithm:
        command += ["--algorithm", algorithm]
    if steps < 10000 and Path(script).name != "Train_D3QN.py":
        command.append("--allow_preflight_failure")
    if guide_prob is not None:
        command += [
            "--guide_prob",
            str(guide_prob),
            "--guide_min_prob",
            str(guide_prob),
        ]
    command += list(extra)
    return command


def _exists(run: Path, names: tuple[str, ...]) -> bool:
    return all((run / name).exists() for name in names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "journal_results" / "v6-smoke-final",
    )
    parser.add_argument("--skip-mps", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    python = sys.executable
    results: list[dict] = []

    _run(
        "S0_environment",
        [
            python,
            str(ROOT / "validate_final_environment.py"),
            "--output",
            str(output / "S0_environment"),
            "--level",
            "low",
            "--order",
            ORDER,
        ],
        output / "S0_environment",
        results,
    )

    s1_root = output / "S1_ca_td3_low"
    _run(
        "S1_ca_td3",
        _continuous_command(
            "Train_SINR.py",
            algorithm="td3_bc",
            guide_prob=1.0,
            output=str(s1_root),
            extra=(
                "--episodes",
                "1",
                "--bc_weight",
                "1",
                "--bc_min_weight",
                "1",
                "--buffer",
                "2000",
                "--train_memory_size",
                "10",
            ),
        ),
        s1_root,
        results,
    )

    s2_root = output / "S2_td3_low"
    _run(
        "S2_td3",
        _continuous_command(
            "Train_SINR.py",
            algorithm="td3",
            output=str(s2_root),
            extra=("--episodes", "1", "--buffer", "2000", "--train_memory_size", "10"),
        ),
        s2_root,
        results,
    )

    for case_id, sequence in (("S3_sa_d3qn", "sa_distance"), ("S4_drl_sa", "sa_service")):
        run_root = output / f"{case_id}_low"
        _run(
            case_id,
            _continuous_command(
                "Train_D3QN.py",
                guide_prob=1.0,
                output=str(run_root),
                extra=(
                    "--episodes",
                    "1",
                    "--checkpoint_interval",
                    "1",
                    "--sequence_method",
                    sequence,
                    "--pretrain_demo_episodes",
                    "0",
                    "--pretrain_updates",
                    "0",
                    "--train_start",
                    "1",
                    "--train_frequency",
                    "1",
                    "--n_step",
                    "1",
                    "--action_repeat",
                    "1",
                    "--buffer",
                    "2000",
                ),
            ),
            run_root,
            results,
        )

    s5_root = output / "S5_ppo_low"
    _run(
        "S5_ppo",
        _continuous_command(
            "Train_PPO.py",
            teacher="none",
            output=str(s5_root),
            extra=(
                "--episodes",
                "1",
                "--checkpoint_interval",
                "1",
                "--pretrain_demo_episodes",
                "0",
                "--pretrain_updates",
                "0",
                "--n_steps",
                "8",
                "--batch_size",
                "8",
                "--update_epochs",
                "1",
            ),
        ),
        s5_root,
        results,
    )

    s6_root = output / "S6_sac_cpu_low"
    _run(
        "S6_sac_cpu",
        _continuous_command(
            "Train_SAC.py",
            teacher="none",
            output=str(s6_root),
            extra=(
                "--episodes",
                "1",
                "--checkpoint_interval",
                "1",
                "--pretrain_demo_episodes",
                "0",
                "--pretrain_updates",
                "0",
                "--train_start",
                "1",
                "--train_frequency",
                "1",
                "--batch_size",
                "8",
                "--buffer",
                "2000",
            ),
        ),
        s6_root,
        results,
    )

    if not args.skip_mps:
        s6m_root = output / "S6b_sac_mps_low"
        _run(
            "S6b_sac_mps",
            _continuous_command(
                "Train_SAC.py",
                steps=5,
                teacher="none",
                output=str(s6m_root),
                device="mps",
                extra=(
                    "--episodes",
                    "1",
                    "--checkpoint_interval",
                    "1",
                    "--pretrain_demo_episodes",
                    "0",
                    "--pretrain_updates",
                    "0",
                    "--train_start",
                    "1",
                    "--train_frequency",
                    "1",
                    "--batch_size",
                    "2",
                    "--buffer",
                    "32",
                ),
            ),
            s6m_root,
            results,
        )

    sequence_script = output / "sequence_smoke.py"
    sequence_script.write_text(
        "\n".join(
            (
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import json",
                "from pathlib import Path",
                "import final_sequences as s",
                "solvers={",
                " 'priga': s.solve_final_priga,",
                " 'distance_tsp': s.distance_tsp_final,",
                " 'communication_tsp': s.communication_tsp_final,",
                " 'weighted_tsp': s.weighted_tsp_final,",
                " 'eega': s.eega_final,",
                " 'sa_distance': s.sa_distance_final,",
                " 'sa_g2a': s.sa_g2a_final,",
                " 'mco_astar_eeap_pso': s.mco_astar_eeap_pso_final,",
                "}",
                "out={}",
                "for name,fn in solvers.items():",
                " order,meta=fn('low',seed=1)",
                " assert sorted(order)==list(range(1,9))",
                " out[name]={'order':order,'meta':meta}",
                f"Path({str(output / 'S7_sequences' / 'sequences.json')!r}).write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')",
            )
        ),
        encoding="utf-8",
    )
    _run(
        "S7_sequences",
        [python, str(sequence_script)],
        output / "S7_sequences",
        results,
    )

    mco_root = output / "S9_mco_low"
    _run(
        "S9_mco",
        [
            python,
            str(ROOT / "run_final_mco.py"),
            "--level",
            "low",
            "--order",
            "8,6,1,2,7,3,5,4",
            "--output",
            str(mco_root),
        ],
        mco_root,
        results,
    )

    required_runs = {
        "S1": s1_root / "baseline" / "low" / "td3_bc",
        "S2": s2_root / "baseline" / "low" / "td3",
        "S3": output / "S3_sa_d3qn_low" / "low" / "d3qn",
        "S4": output / "S4_drl_sa_low" / "low" / "d3qn",
        "S5": s5_root / "A" / "low" / "ppo",
        "S6": s6_root / "A" / "low" / "sac",
        "S9": mco_root,
    }
    assertions = {}
    for case_id, run in required_runs.items():
        if case_id == "S9":
            assertions[case_id] = _exists(
                run, ("metrics.json", "eval_history.json", "run_config.json", "trajectory.npz")
            )
        else:
            assertions[case_id] = _exists(
                run, ("eval_history.json", "run_config.json", "training_history.npz")
            )
    assertions["S7"] = _exists(output / "S7_sequences", ("sequences.json",))
    assertions["S0"] = _exists(
        output / "S0_environment", ("environment_acceptance.json",)
    )
    if not all(assertions.values()):
        raise RuntimeError(f"smoke artifact assertions failed: {assertions}")
    manifest = {
        "status": "pass",
        "protocol": "paper-final-v1",
        "results": results,
        "artifact_assertions": assertions,
        "failure_semantics": (
            "Short smoke horizons intentionally terminate with timeout; the "
            "eval records retain timeout and feasible=false rather than a "
            "fabricated task value."
        ),
    }
    (output / "smoke_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
