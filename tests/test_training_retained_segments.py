from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastsim_recording_format import FSRWriter

from fastsim_fsr_viewer import FSRDocument, RangeQuery, ViewerInputError
from fastsim_fsr_viewer.training import EpisodeProjection
from fastsim_fsr_viewer.training.projection import _retained_source_segments


def _fixture(path: Path, *, second_action=True, second_camera=True, compact=False) -> Path:
    manifest = {
        'run_id': 'merged-run', 'plan_digest': 'b' * 64,
        'observations': [{'key': 'robot.joint_position', 'entity_id': 'robots.g2', 'shape': [1],
                          'dtype': 'float64', 'unit': 'rad', 'schema': 'robot.joint-position@1'}],
        'control_targets': [{'entity_id': 'robots.g2', 'resource_group': 'arm', 'command_spaces': [
            {'command_space_id': 'joint.position@1', 'axes': [{'name': 'shoulder', 'units': ['rad']}]}]}],
        'source_data': {'schema': 'fastsim-replay-source-data/1', 'mode': 'retained_frames',
            'source_fsr_sha256': 'a' * 64, 'source_run_id': 'original-run',
            'source_manifest_asset': 'replay.source_manifest', 'frame_map_asset': 'replay.frame_map',
            'segments': [{'generation': 1, 'start_tick': start, 'end_tick_exclusive': start + 2,
                          'start_sim_time_s': start / 10, 'end_sim_time_s_exclusive': (start + 2) / 10}
                         for start in (0, 10)]},
    }
    if compact:
        source = manifest['source_data']
        source['timeline'] = 'compact'
        source['payload_clock'] = 'source'
        source['source_segments'] = source['segments']
        source['segments'] = [{'generation': 1, 'start_tick': start, 'end_tick_exclusive': start + 2}
                              for start in (0, 2)]
    with path.open('w+b') as port:
        writer = FSRWriter(port)
        writer.write_manifest(manifest)
        for schema in ('fastsim-observation-selection/1', 'fastsim-applied-control-frame/1', 'sensor.camera.rgb/1'):
            writer.define_schema(schema, {'schema': schema})
        writer.define_stream('observations.numeric', 'fastsim-observation-selection/1', required=True,
            media_type='application/json', payload_codec='fastsim-observation-json-v1', attributes={'kind': 'observation'})
        writer.define_stream('control.applied', 'fastsim-applied-control-frame/1', required=True,
            media_type='application/json', payload_codec='fastsim-applied-control-frame-json-v1', attributes={'kind': 'control.applied'})
        for camera in ('head', 'left', 'right'):
            writer.define_stream(f'cameras.{camera}.rgb', 'sensor.camera.rgb/1', required=False,
                media_type='image/rgb', payload_codec='rgb24-srgb', attributes={'camera': camera,
                'camera_role': 'rgb', 'shape': [2, 2, 3], 'dtype': 'uint8', 'layout': 'HWC', 'color_space': 'srgb', 'kind': 'media'})
        sequence, streams = 0, {}
        def write(stream, tick, payload):
            nonlocal sequence
            sequence += 1
            streams[stream] = streams.get(stream, 0) + 1
            output_tick = tick - 8 if compact and tick >= 10 else tick
            writer.write_record(stream, record_sequence=sequence, source_sequence=streams[stream], generation=1,
                tick=output_tick, sim_time_s=output_tick / 10, attributes={},
                payload=payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        for tick in (0, 1, 10, 11):
            if tick < 10 or second_camera:
                for camera in ('head', 'left', 'right'):
                    write(f'cameras.{camera}.rgb', tick, bytes([tick, 70, 140]) * 4)
            write('observations.numeric', tick, {'sim_tick': tick + 100, 'generation': 999, 'sim_time_s': 999, 'values': {'robot.joint_position': {
                'entity_id': 'robots.g2', 'value': [tick / 100]}}})
            if tick == 1 or (tick == 11 and second_action):
                write('control.applied', tick, {'commands': [{'resource': {'entity_id': 'robots.g2', 'group': 'arm'},
                    'command_space': 'joint.position@1', 'dtype': 'float64', 'axes': ['shoulder'],
                    'values': [tick / 10], 'units': ['rad']}]})
        writer.finalize(completion={'status': 'complete'}, last_record_sequence=sequence,
                        primary_integrity='complete', command_replayable=True)
    return path


def test_retained_segments_split_causal_transitions_and_reset_action_camera_hold(tmp_path):
    path = _fixture(tmp_path / 'merged.fsr', second_action=False, second_camera=False)
    with FSRDocument.open(path) as document:
        dataset = EpisodeProjection(document).project()
        ranged = EpisodeProjection(document).project(query=RangeQuery(generation=1, start_tick=10))
    assert [[s.tick for s in e.steps] for e in dataset.episodes] == [[0, 1], [10, 11]]
    assert len({e.episode_id for e in dataset.episodes}) == 2
    assert dataset.episodes[0].steps[0].action_valid == (True,)
    assert dataset.episodes[0].steps[-1].action_valid == (False,)
    assert dataset.episodes[1].steps[0].action_valid == (False,)
    assert dataset.episodes[1].steps[0].camera_frames == ()
    assert ranged.episodes[0].episode_id == dataset.episodes[1].episode_id
    assert ranged.episodes[0].steps[0].action_valid == (False,)


def test_retained_segments_real_fsr_to_lerobot_three_camera_export(tmp_path):
    import pyarrow.parquet as pq
    from fastsim_fsr_viewer.training.lerobot import export_lerobot_v3
    from fastsim_fsr_viewer.training.registry import TrainingExportRuntime
    path = _fixture(tmp_path / 'merged.fsr')
    with FSRDocument.open(path) as document:
        dataset = EpisodeProjection(document).project()
        result = export_lerobot_v3(document, dataset, tmp_path / 'lerobot',
            options={'invalid_action_policy': 'reject'}, runtime=TrainingExportRuntime(max_bytes=64 << 20))
    rows = pq.read_table(tmp_path / 'lerobot/data/chunk-000/file-000.parquet').to_pylist()
    assert len(rows) == 2  # two real transitions, never the removed 1 -> 10 jump
    assert [r['episode_index'] for r in rows] == [0, 1]
    assert all(r['fastsim.action_valid'] == [True] for r in rows)
    assert len(list((tmp_path / 'lerobot/videos').glob('*/chunk-000/file-000.mp4'))) == 3
    assert result['native_format'] == 'LeRobotDataset v3.0'


def test_retained_segments_missing_applied_is_not_a_valid_training_action(tmp_path):
    from fastsim_fsr_viewer.training.lerobot import export_lerobot_v3
    path = _fixture(tmp_path / 'no-second-action.fsr', second_action=False)
    with FSRDocument.open(path) as document:
        dataset = EpisodeProjection(document).project()
        with pytest.raises(ViewerInputError, match='applied'):
            export_lerobot_v3(document, dataset, tmp_path / 'rejected', options={'invalid_action_policy': 'reject'})


@pytest.mark.parametrize('segments', [
    [{'generation': 1, 'start_tick': 3, 'end_tick_exclusive': 3}],
    [{'generation': 1, 'start_tick': 0, 'end_tick_exclusive': 4}, {'generation': 1, 'start_tick': 3, 'end_tick_exclusive': 5}],
    [{'generation': True, 'start_tick': 0, 'end_tick_exclusive': 4}],
])
def test_invalid_retained_segment_contract_rejected(segments):
    with pytest.raises(ViewerInputError):
        _retained_source_segments({'source_data': {'schema': 'fastsim-replay-source-data/1', 'mode': 'retained_frames', 'segments': segments}}, 100)


def test_contiguous_cells_are_one_segment_and_unknown_schema_fails():
    source = {'schema': 'fastsim-replay-source-data/1', 'mode': 'retained_frames', 'segments': [
        {'generation': 1, 'start_tick': 0, 'end_tick_exclusive': 2},
        {'generation': 1, 'start_tick': 2, 'end_tick_exclusive': 4}]}
    assert _retained_source_segments({'source_data': source}, 10) == {1: ((0, 4),)}
    source['schema'] = 'unknown'
    with pytest.raises(ViewerInputError, match='unsupported'):
        _retained_source_segments({'source_data': source}, 10)


def test_camera_export_rejects_uncovered_segment_start_instead_of_using_old_image(tmp_path):
    from fastsim_fsr_viewer.training.lerobot import export_lerobot_v3
    path = _fixture(tmp_path / 'missing-camera.fsr', second_camera=False)
    with FSRDocument.open(path) as document:
        dataset = EpisodeProjection(document).project()
        with pytest.raises(ViewerInputError, match='missing cameras'):
            export_lerobot_v3(document, dataset, tmp_path / 'rejected', options={'invalid_action_policy': 'reject'})


def _real_source_fixture(path):
    import base64
    source = json.loads((Path(__file__).parent / 'fixtures/retained-g2-source-sample.json').read_text())
    manifest = source['manifest']
    manifest['source_data'] = {'schema': 'fastsim-replay-source-data/1', 'mode': 'retained_frames',
        'source_fsr_sha256': source['source_fsr_sha256'], 'source_run_id': manifest['run_id'],
        'segments': [{'generation': 1, 'start_tick': 2112, 'end_tick_exclusive': 2116}]}
    with path.open('w+b') as port:
        writer = FSRWriter(port)
        writer.write_manifest(manifest)
        for stream, schema in [('observations.numeric', 'fastsim-observation-selection/1'),
                               ('control.applied', 'fastsim-applied-control-frame/1')]:
            writer.define_schema(schema, {'schema': schema})
            writer.define_stream(stream, schema, required=True, media_type='application/json',
                                 payload_codec='fastsim-portable-json-v1', attributes={})
        streams = {}
        for sequence, record in enumerate(source['records'], 1):
            m = record['metadata']; stream = m['stream_id']
            streams[stream] = streams.get(stream, 0) + 1
            writer.write_record(stream, record_sequence=sequence, source_sequence=streams[stream],
                generation=m['generation'], tick=m['tick'], sim_time_s=m['sim_time_s'],
                attributes=m['attributes'], payload=base64.b64decode(record['payload']))
        writer.finalize(completion={'status': 'complete'}, last_record_sequence=sequence,
                        primary_integrity='complete', command_replayable=True)
    return path, manifest


def test_real_g2_source_retained_subset_exports_eleven_axes_with_honest_mask(tmp_path):
    import pyarrow.parquet as pq
    from fastsim_fsr_viewer.training.lerobot import export_lerobot_v3
    from fastsim_fsr_viewer.training.projection import _projection_contract
    path, manifest = _real_source_fixture(tmp_path / 'real-source.fsr')
    # Ordinary recordings retain their existing full-coverage requirement.
    with pytest.raises(ViewerInputError):
        _projection_contract(manifest)
    with FSRDocument.open(path) as document:
        dataset = EpisodeProjection(document).project()
        assert len(dataset.axes) == 11
        assert [axis.joint_index for axis in dataset.axes] == [0, 1, 2, 18, 19, 20, 21, 22, 23, 24, 34]
        assert [s.tick for s in dataset.episodes[0].steps] == [2112, 2113, 2114, 2115]
        assert all(step.action_valid == (True,) * 10 + (False,) for step in dataset.episodes[0].steps[:-1])
        export_lerobot_v3(document, dataset, tmp_path / 'default-export')
        with pytest.raises(ViewerInputError, match='applied control'):
            export_lerobot_v3(document, dataset, tmp_path / 'strict-export',
                              options={'invalid_action_policy': 'reject'})
    rows = pq.read_table(tmp_path / 'default-export/data/chunk-000/file-000.parquet').to_pylist()
    assert len(rows) == 3
    assert all(len(row['observation.state']) == 11 for row in rows)
    assert all(row['fastsim.action_valid'] == [True] * 10 + [False] for row in rows)
    # Retained-mode projection still validates the original physical units.
    manifest['observations'][0]['unit'] = 'm'
    with pytest.raises(ViewerInputError, match='units'):
        _projection_contract(manifest, recorded_axes_only=True)


def test_compact_clock_adjacent_source_segments_stay_separate(tmp_path):
    path = _fixture(tmp_path / 'compact.fsr', compact=True, second_action=False, second_camera=False)
    with FSRDocument.open(path) as document:
        dataset = EpisodeProjection(document).project()
    assert [[s.tick for s in e.steps] for e in dataset.episodes] == [[0, 1], [2, 3]]
    assert [[s.sim_time_s for s in e.steps] for e in dataset.episodes] == [[0, .1], [.2, .3]]
    assert all(e.generation == 1 for e in dataset.episodes)
    assert dataset.episodes[1].steps[0].camera_frames == ()
    assert dataset.episodes[1].steps[0].action_valid == (False,)
