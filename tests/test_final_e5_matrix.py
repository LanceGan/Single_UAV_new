from pathlib import Path

import run_final_e5 as matrix
from run_final_mco import FinalGridGraph
from simulation_protocol import PROTOCOL


def test_final_e5_has_eight_pipelines_and_no_transformer_baseline():
    assert len(matrix.PIPELINES) == 8
    ids = {pipeline.pipeline_id for pipeline in matrix.PIPELINES}
    assert "mco_astar_eeap_pso" in ids
    assert "drl_sa" in ids
    assert not any("transformer" in value.lower() for value in ids)


def test_mco_final_grid_edge_is_exactly_one_world_move():
    graph = FinalGridGraph(PROTOCOL.world_length, PROTOCOL.world_speed_max)
    assert graph.spacing == 0.02
    assert graph.nx == graph.ny == 1001
    assert len(graph.positions) == 1001 * 1001


def test_ca_td3_matrix_command_records_frozen_parameters(tmp_path):
    pipeline = next(item for item in matrix.PIPELINES if item.pipeline_id == "drm_ho")
    command = matrix.build_command(
        pipeline=pipeline,
        level="low",
        order=[1, 2, 3, 4, 5, 6, 7, 8],
        output=matrix.run_dir(tmp_path, pipeline, "low"),
        base=tmp_path / pipeline.pipeline_id,
        python="python3",
    )
    text = " ".join(command)
    assert "--protocol_mode final" in text
    assert "--total_steps 10000" in text
    assert "--outage_max_s 5.0" in text
    assert "--episodes 3000" in text
    assert "--guide_min_prob 0.5" in text
    assert "--order 1,2,3,4,5,6,7,8" in text
