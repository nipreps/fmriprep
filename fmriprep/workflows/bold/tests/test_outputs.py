"""Tests for BOLD derivative output workflows and timing metadata."""

from unittest import mock

import pytest

from fmriprep.workflows.bold.outputs import (
    init_ds_bold_native_wf,
    init_ds_volumes_wf,
    prepare_timing_parameters,
)


@pytest.mark.parametrize(
    ('metadata', 'ignore'),
    [
        pytest.param(
            {'RepetitionTime': 0.8, 'SliceTiming': [0.0, 0.2, 0.4, 0.6] * 2},
            [],
            id='mb2-continuous-stc',
        ),
        pytest.param(
            {'RepetitionTime': 0.8, 'SliceTiming': [0.0, 0.2, 0.4, 0.6] * 2},
            ['slicetiming'],
            id='mb2-continuous-no-stc',
        ),
        pytest.param(
            {'RepetitionTime': 0.8, 'SliceTiming': [0.0, 0.4, 0.2, 0.6, 0.0, 0.4, 0.2, 0.6]},
            [],
            id='mb2-interleaved-continuous',
        ),
        pytest.param(
            {
                'RepetitionTime': 0.72,
                'SliceTiming': [0.0, 0.08, 0.16, 0.24, 0.32, 0.40, 0.48, 0.56, 0.64] * 8,
            },
            [],
            id='hcp-mb8-continuous',
        ),
        pytest.param(
            {
                'RepetitionTime': 0.8,
                'SliceTiming': [
                    0.0,
                    0.0725,
                    0.145,
                    0.2175,
                    0.29,
                    0.3625,
                    0.4375,
                    0.51,
                    0.5825,
                    0.655,
                    0.7275,
                ]
                * 6,
            },
            [],
            id='siemens-2p5ms-mb6-continuous',
        ),
    ],
)
def test_prepare_timing_parameters_multiband_continuous(metadata, ignore):
    """Continuous multiband acquisitions must not emit a spurious DelayTime."""
    with mock.patch('fmriprep.config.workflow.ignore', ignore):
        result = prepare_timing_parameters(metadata)

    assert 'DelayTime' not in result
    assert 'SliceTiming' not in result
    assert result['RepetitionTime'] == metadata['RepetitionTime']
    assert result['SliceTimingCorrected'] is (not ignore)


@pytest.mark.parametrize('ignore', [[], ['slicetiming']], ids=['stc', 'no-stc'])
def test_prepare_timing_parameters_multiband_sparse_tr(ignore):
    """Sparse constant-TR multiband runs derive DelayTime from unique slice groups."""
    single_band = {'RepetitionTime': 2.0, 'SliceTiming': [0.0, 0.2, 0.4, 0.6]}
    multi_band = {'RepetitionTime': 2.0, 'SliceTiming': [0.0, 0.2, 0.4, 0.6] * 2}

    with mock.patch('fmriprep.config.workflow.ignore', ignore):
        expected = prepare_timing_parameters(single_band)
        result = prepare_timing_parameters(multi_band)

    assert result == expected
    assert result['DelayTime'] == pytest.approx(1.2)


@pytest.mark.parametrize('ignore', [[], ['slicetiming']], ids=['stc', 'no-stc'])
def test_prepare_timing_parameters_multiband_volume_timing(ignore):
    """Variable-TR multiband runs derive AcquisitionDuration from unique slice groups."""
    volume_timing = [0.0, 1.0, 2.0, 5.0, 6.0, 7.0]
    single_band = {'VolumeTiming': volume_timing, 'SliceTiming': [0.0, 0.2, 0.4, 0.6, 0.8]}
    multi_band = {'VolumeTiming': volume_timing, 'SliceTiming': [0.0, 0.2, 0.4, 0.6, 0.8] * 2}

    with mock.patch('fmriprep.config.workflow.ignore', ignore):
        expected = prepare_timing_parameters(single_band)
        result = prepare_timing_parameters(multi_band)

    assert result == expected
    assert result['AcquisitionDuration'] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ('metadata', 'expected_absent', 'preserved'),
    [
        pytest.param(
            {'RepetitionTime': 2.0, 'SliceTiming': [0.0, 0.0, 0.0]},
            'DelayTime',
            {},
            id='tr-no-delay',
        ),
        pytest.param(
            {'RepetitionTime': 2.0, 'DelayTime': 0.5, 'SliceTiming': [0.0, 0.0, 0.0]},
            None,
            {'DelayTime': 0.5},
            id='tr-preserves-delay',
        ),
        pytest.param(
            {'VolumeTiming': [0.0, 2.0, 4.0], 'SliceTiming': [0.0, 0.0, 0.0]},
            'AcquisitionDuration',
            {},
            id='vt-no-acqdur',
        ),
        pytest.param(
            {
                'VolumeTiming': [0.0, 2.0, 4.0],
                'AcquisitionDuration': 1.0,
                'SliceTiming': [0.0, 0.0, 0.0],
            },
            None,
            {'AcquisitionDuration': 1.0},
            id='vt-preserves-acqdur',
        ),
    ],
)
def test_prepare_timing_parameters_all_simultaneous(metadata, expected_absent, preserved):
    """All-simultaneous SliceTiming does not fabricate DelayTime=TR or AcquisitionDuration=0."""
    with mock.patch('fmriprep.config.workflow.ignore', []):
        result = prepare_timing_parameters(metadata)

    if expected_absent is not None:
        assert expected_absent not in result
    for key, value in preserved.items():
        assert result[key] == value
    assert result['SliceTimingCorrected'] is True
    assert result['StartTime'] == 0.0


@pytest.mark.parametrize(
    ('metadata', 'ignore', 'expected'),
    [
        pytest.param(
            {'RepetitionTime': 0.8, 'SliceTiming': [0.0, 0.2, 0.4, 0.6]},
            [],
            {'RepetitionTime': 0.8, 'SliceTimingCorrected': True, 'StartTime': 0.3},
            id='singleband-continuous',
        ),
        pytest.param(
            {'RepetitionTime': 2.0, 'SliceTiming': [0.0, 0.2, 0.4, 0.6]},
            [],
            {
                'RepetitionTime': 2.0,
                'SliceTimingCorrected': True,
                'DelayTime': 1.2,
                'StartTime': 0.3,
            },
            id='singleband-sparse',
        ),
        pytest.param(
            {
                'VolumeTiming': [0.0, 1.0, 2.0, 5.0, 6.0, 7.0],
                'SliceTiming': [0.0, 0.2, 0.4, 0.6, 0.8],
            },
            [],
            {
                'VolumeTiming': [0.0, 1.0, 2.0, 5.0, 6.0, 7.0],
                'SliceTimingCorrected': True,
                'AcquisitionDuration': 1.0,
                'StartTime': 0.4,
            },
            id='singleband-volume-timing',
        ),
        pytest.param(
            {'RepetitionTime': 2.0, 'SliceTiming': []},
            [],
            {'RepetitionTime': 2.0, 'SliceTimingCorrected': False},
            id='empty-slice-timing',
        ),
        pytest.param(
            {'RepetitionTime': 2.0, 'SliceTiming': [0.0]},
            [],
            {'RepetitionTime': 2.0, 'SliceTimingCorrected': False},
            id='single-slice-timing',
        ),
    ],
)
def test_prepare_timing_parameters_singleband_preserved(metadata, ignore, expected):
    """Single-band and degenerate SliceTiming inputs retain their existing outputs."""
    with mock.patch('fmriprep.config.workflow.ignore', ignore):
        result = prepare_timing_parameters(metadata)

    assert result == expected


def test_ds_bold_workflows_multiband_timing_metadata():
    """BOLD datasink workflows omit DelayTime for continuous multiband acquisitions."""
    mb_metadata = {
        'RepetitionTime': 0.8,
        'SliceTiming': [0.0, 0.2, 0.4, 0.6] * 2,
        'TaskName': 'rest',
    }
    with mock.patch('fmriprep.config.workflow.ignore', []):
        native_wf = init_ds_bold_native_wf(
            source_file='sub-01_task-rest_bold.nii.gz',
            bids_root='.',
            output_dir='.',
            multiecho=False,
            bold_output=True,
            echo_output=False,
            all_metadata=[mb_metadata],
        )
        volumes_wf = init_ds_volumes_wf(
            source_file='sub-01_task-rest_bold.nii.gz',
            bids_root='.',
            output_dir='.',
            multiecho=False,
            metadata=mb_metadata,
        )

    for wf in (native_wf, volumes_wf):
        meta = wf.get_node('ds_bold').interface._metadata
        assert 'DelayTime' not in meta
        assert meta['RepetitionTime'] == 0.8
        assert meta['SliceTimingCorrected'] is True
        assert meta['StartTime'] == pytest.approx(0.3)
