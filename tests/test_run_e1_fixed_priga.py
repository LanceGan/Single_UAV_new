import run_e1_fixed_priga as runner


def test_actor_manifest_covers_three_methods_and_levels():
    runs = runner.actor_runs()

    assert len(runs) == 9
    assert {
        (run.method, run.level) for run in runs
    } == {
        (method, level)
        for method in ("ca_td3", "capud_ppo", "sa_d3qn")
        for level in runner.LEVELS
    }


def test_context_uses_common_priga_order_and_five_second_evaluation_gate():
    run = next(
        item
        for item in runner.actor_runs()
        if item.method == "ca_td3" and item.level == "high"
    )
    context = runner.build_context(run)

    assert context.order == runner.PRIGA_ORDER
    assert context.outage_max_s == 5.0
    assert context.config["outage_max_s"] == 2.0
    assert context.payloads_mb.tolist() == [102, 108, 147, 138, 132, 118, 127, 128]


def test_context_accepts_an_alternative_diagnostic_order():
    run = next(
        item
        for item in runner.actor_runs()
        if item.method == "ca_td3" and item.level == "low"
    )
    order = (1, 4, 7, 2, 3, 5, 6, 8)

    context = runner.build_context(run, order=order)

    assert context.order == order
    assert context.config["order"] == list(order)


def test_summary_uses_trajectory_mean_uplink_rate(tmp_path):
    report = {
        "mission_complete": True,
        "qos_feasible": False,
        "visited_inspection_points": 8,
        "uploaded_mb": 300.0,
        "expected_upload_mb": 300.0,
        "flight_distance_m": 8000.0,
        "average_speed_mps": 16.0,
        "mean_uplink_rate_mb_s": 2.6,
        "mean_upload_rate_mb_s": 2.8,
        "task_time_s": 500.0,
        "transmission_delay_s": 100.0,
        "outage_time_s": 6.0,
        "outage_limit_s": 5.0,
    }
    row = runner._summary_row(
        report,
        "ca_td3",
        "low",
        tmp_path,
    )

    assert row["mean_uplink_rate_mb_s"] == 2.6
    assert row["upload_active_mean_rate_mb_s"] == 2.8
    assert row["qos_feasible"] is False


def test_mco_placeholder_is_explicitly_left_blank():
    row = runner._blank_mco_row("high")

    assert row["method_id"] == "mco_astar"
    assert row["termination_reason"] == "not_evaluated"
    assert row["flight_distance_m"] is None
    assert row["average_speed_mps"] is None
    assert row["qos_feasible"] is None
    assert row["mean_uplink_rate_mb_s"] is None
