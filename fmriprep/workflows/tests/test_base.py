from pathlib import Path
from unittest.mock import patch

import bids
import nibabel as nb
import numpy as np
import pytest
from nipype.interfaces.base import Undefined
from nipype.pipeline.engine.utils import generate_expanded_graph
from niworkflows.utils.testing import generate_bids_skeleton
from sdcflows.fieldmaps import clear_registry
from sdcflows.utils.wrangler import find_estimators

from ... import config
from ...utils.testing import deriv_skeleton, write_derivatives
from ..base import (
    get_estimator,
    init_fmriprep_wf,
    init_single_subject_wf,
    map_fieldmap_estimation,
)
from ..tests import mock_config
from .layouts import get_layout


@pytest.fixture(scope='module', autouse=True)
def _quiet_logger():
    import logging

    logger = logging.getLogger('nipype.workflow')
    old_level = logger.getEffectiveLevel()
    logger.setLevel(logging.ERROR)
    yield
    logger.setLevel(old_level)


@pytest.fixture(autouse=True)
def _reset_sdcflows_registry():
    yield
    clear_registry()


@pytest.fixture(scope='module')
def _layout_cache():
    """Cache layouts across tests to avoid regenerating BIDS directories."""
    return {}


@pytest.fixture(scope='module')
def bids_root(tmp_path_factory, _layout_cache):
    """Default fixture using the "no_session" layout."""
    return _make_bids_root(tmp_path_factory, 'no_session', _layout_cache)


def _make_bids_root(tmp_path_factory, layout_id: str, cache: dict):
    """Helper to create a BIDS directory from a layout spec."""
    if layout_id in cache:
        return cache[layout_id]

    base = tmp_path_factory.mktemp('base')
    bids_dir = base / layout_id

    layout = get_layout(layout_id)
    generate_bids_skeleton(bids_dir, layout)
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for bold_path in bids_dir.glob('sub-01/**/*.nii.gz'):
        img.to_filename(bold_path)
    cache[layout_id] = bids_dir
    return bids_dir


@pytest.fixture(scope='module')
def bids_root_factory(tmp_path_factory, _layout_cache):
    """Factory fixture — call with any layout to get a BIDS root."""

    def _factory(layout):
        return _make_bids_root(tmp_path_factory, layout, _layout_cache)

    return _factory


def _make_params(
    bold2anat_init: str = 'auto',
    dummy_scans: int | None = None,
    me_output_echos: bool = False,
    medial_surface_nan: bool = False,
    project_goodvoxels: bool = False,
    cifti_output: bool | str = False,
    run_msmsulc: bool = True,
    skull_strip_t1w: str = 'auto',
    use_syn_sdc: str | bool = False,
    freesurfer: bool = True,
    ignore: list[str] | None = None,
    force: list[str] | None = None,
    bids_filters: dict | None = None,
):
    if ignore is None:
        ignore = []
    if force is None:
        force = []
    if bids_filters is None:
        bids_filters = {}
    return (
        bold2anat_init,
        dummy_scans,
        me_output_echos,
        medial_surface_nan,
        project_goodvoxels,
        cifti_output,
        run_msmsulc,
        skull_strip_t1w,
        use_syn_sdc,
        freesurfer,
        ignore,
        force,
        bids_filters,
    )


@pytest.mark.parametrize('level', ['minimal', 'resampling', 'full'])
@pytest.mark.parametrize('anat_only', [False, True])
@pytest.mark.parametrize(
    (
        'bold2anat_init',
        'dummy_scans',
        'me_output_echos',
        'medial_surface_nan',
        'project_goodvoxels',
        'cifti_output',
        'run_msmsulc',
        'skull_strip_t1w',
        'use_syn_sdc',
        'freesurfer',
        'ignore',
        'force',
        'bids_filters',
    ),
    [
        _make_params(),
        _make_params(bold2anat_init='t1w'),
        _make_params(bold2anat_init='t2w'),
        _make_params(bold2anat_init='header'),
        _make_params(force=['bbr']),
        _make_params(force=['no-bbr']),
        _make_params(bold2anat_init='header', force=['bbr']),
        # Currently disabled
        # _make_params(bold2anat_init="header", force=['no-bbr']),
        _make_params(dummy_scans=2),
        _make_params(me_output_echos=True),
        _make_params(medial_surface_nan=True),
        _make_params(cifti_output='91k'),
        _make_params(cifti_output='91k', project_goodvoxels=True),
        _make_params(cifti_output='91k', project_goodvoxels=True, run_msmsulc=False),
        _make_params(cifti_output='91k', run_msmsulc=False),
        _make_params(skull_strip_t1w='force'),
        _make_params(skull_strip_t1w='skip'),
        _make_params(use_syn_sdc='warn', ignore=['fieldmaps'], force=['syn-sdc']),
        _make_params(freesurfer=False),
        _make_params(freesurfer=False, force=['bbr']),
        _make_params(freesurfer=False, force=['no-bbr']),
        # Currently unsupported:
        # _make_params(freesurfer=False, bold2anat_init="header"),
        # _make_params(freesurfer=False, bold2anat_init="header", force=['bbr']),
        # _make_params(freesurfer=False, bold2anat_init="header", force=['no-bbr']),
        # Regression test for gh-3154:
        _make_params(bids_filters={'sbref': {'suffix': 'sbref'}}),
    ],
)
def test_init_fmriprep_wf(
    bids_root: Path,
    level: str,
    anat_only: bool,
    bold2anat_init: str,
    dummy_scans: int | None,
    me_output_echos: bool,
    medial_surface_nan: bool,
    project_goodvoxels: bool,
    cifti_output: bool | str,
    run_msmsulc: bool,
    skull_strip_t1w: str,
    use_syn_sdc: str | bool,
    freesurfer: bool,
    ignore: list[str],
    force: list[str],
    bids_filters: dict,
):
    with mock_config(bids_dir=bids_root):
        config.workflow.level = level
        config.workflow.anat_only = anat_only
        config.workflow.bold2anat_init = bold2anat_init
        config.workflow.dummy_scans = dummy_scans
        config.execution.me_output_echos = me_output_echos
        config.workflow.medial_surface_nan = medial_surface_nan
        config.workflow.project_goodvoxels = project_goodvoxels
        config.workflow.run_msmsulc = run_msmsulc
        config.workflow.skull_strip_t1w = skull_strip_t1w
        config.workflow.cifti_output = cifti_output
        config.workflow.run_reconall = freesurfer
        config.workflow.ignore = ignore
        config.workflow.force = force
        config.workflow.use_syn_sdc = use_syn_sdc
        before = config.get(flat=True)
        with patch.dict('fmriprep.config.execution.bids_filters', bids_filters):
            wf = init_fmriprep_wf()
        assert config.get(flat=True) == before

    generate_expanded_graph(wf._create_flat_graph())


def test_init_fmriprep_wf_sanitize_fmaps(tmp_path):
    bids_dir = tmp_path / 'bids'

    spec = get_layout('no_session')
    spec['01']['func'][0]['metadata']['B0FieldSource'] = 'epi<<run1>>'
    spec['01']['fmap'][2]['metadata']['B0FieldIdentifier'] = 'epi<<run1>>'
    spec['01']['fmap'][3]['metadata']['B0FieldIdentifier'] = 'epi<<run1>>'
    del spec['01']['func'][4:]

    generate_bids_skeleton(bids_dir, spec)
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for img_path in bids_dir.glob('sub-01/*/*.nii.gz'):
        img.to_filename(img_path)

    with mock_config(bids_dir=bids_dir):
        wf = init_fmriprep_wf()
    generate_expanded_graph(wf._create_flat_graph())


def test_init_fmriprep_wf_sanitize_plus(tmp_path):
    bids_dir = tmp_path / 'bids'

    spec = get_layout('no_session')
    spec['01']['func'][0]['acquisition'] = 'mb4+pf68th'
    spec['01']['anat'][0]['acquisition'] = 'memprage+rms'
    spec['01']['anat'][1]['acquisition'] = 'memprage'
    spec['01']['fmap'][2]['acquisition'] = 'sbref+pf68th'
    spec['01']['fmap'][3]['acquisition'] = 'sbref+pf68th'
    del spec['01']['func'][4:]

    generate_bids_skeleton(bids_dir, spec)
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for img_path in bids_dir.glob('sub-01/*/*.nii.gz'):
        img.to_filename(img_path)

    with mock_config(bids_dir=bids_dir):
        wf = init_fmriprep_wf()
    generate_expanded_graph(wf._create_flat_graph())


def test_get_estimator_none(tmp_path):
    bids_dir = tmp_path / 'bids'

    # No IntendedFors/B0Fields
    generate_bids_skeleton(bids_dir, get_layout('no_session'))
    layout = bids.BIDSLayout(bids_dir)
    bold_files = sorted(
        layout.get(suffix='bold', task='rest', extension='.nii.gz', return_type='file')
    )

    assert get_estimator(layout, bold_files[0]) == ()
    assert get_estimator(layout, bold_files[1]) == ()


def test_get_estimator_b0field_and_intendedfor(tmp_path):
    bids_dir = tmp_path / 'bids'

    # Set B0FieldSource for run 1
    spec = get_layout('no_session')
    spec['01']['func'][0]['metadata']['B0FieldSource'] = 'epi'
    spec['01']['fmap'][2]['metadata']['B0FieldIdentifier'] = 'epi'
    spec['01']['fmap'][3]['metadata']['B0FieldIdentifier'] = 'epi'

    # Set IntendedFor for run 2
    spec['01']['fmap'][0]['metadata']['IntendedFor'] = 'func/sub-01_task-rest_run-2_bold.nii.gz'

    generate_bids_skeleton(bids_dir, spec)
    layout = bids.BIDSLayout(bids_dir)
    _ = find_estimators(layout=layout, subject='01')

    bold_files = sorted(
        layout.get(suffix='bold', task='rest', extension='.nii.gz', return_type='file')
    )

    assert get_estimator(layout, bold_files[0]) == ('epi',)
    # if B0FieldIdentifiers are found, IntendedFor will not be used
    assert get_estimator(layout, bold_files[1]) == ()


def test_get_estimator_intendedfor(tmp_path):
    bids_dir = tmp_path / 'bids'

    # Set B0FieldSource for run 1
    spec = get_layout('no_session')
    spec['01']['fmap'][0]['metadata']['IntendedFor'] = 'func/sub-01_task-rest_run-2_bold.nii.gz'

    generate_bids_skeleton(bids_dir, spec)
    layout = bids.BIDSLayout(bids_dir)
    _ = find_estimators(layout=layout, subject='01')

    bold_files = sorted(
        layout.get(suffix='bold', task='rest', extension='.nii.gz', return_type='file')
    )

    assert get_estimator(layout, bold_files[1]) == ('auto_00000',)


def test_get_estimator_overlapping_specs(tmp_path):
    bids_dir = tmp_path / 'bids'

    # Set B0FieldSource for both runs
    spec = get_layout('no_session')
    spec['01']['func'][0]['metadata']['B0FieldSource'] = 'epi'
    spec['01']['func'][1]['metadata']['B0FieldSource'] = 'epi'
    spec['01']['fmap'][2]['metadata']['B0FieldIdentifier'] = 'epi'
    spec['01']['fmap'][3]['metadata']['B0FieldIdentifier'] = 'epi'

    # Set IntendedFor for both runs
    spec['01']['fmap'][0]['metadata']['IntendedFor'] = [
        'func/sub-01_task-rest_run-1_bold.nii.gz',
        'func/sub-01_task-rest_run-2_bold.nii.gz',
    ]

    generate_bids_skeleton(bids_dir, spec)
    layout = bids.BIDSLayout(bids_dir)
    _ = find_estimators(layout=layout, subject='01')

    bold_files = sorted(
        layout.get(suffix='bold', task='rest', extension='.nii.gz', return_type='file')
    )

    # B0Fields take precedence
    assert get_estimator(layout, bold_files[0]) == ('epi',)
    assert get_estimator(layout, bold_files[1]) == ('epi',)


def test_get_estimator_multiple_b0fields(tmp_path):
    bids_dir = tmp_path / 'bids'

    # Set B0FieldSource for both runs
    spec = get_layout('no_session')
    spec['01']['func'][0]['metadata']['B0FieldSource'] = ('epi', 'phasediff')
    spec['01']['func'][1]['metadata']['B0FieldSource'] = 'epi'
    spec['01']['fmap'][0]['metadata']['B0FieldIdentifier'] = 'phasediff'
    spec['01']['fmap'][1]['metadata']['B0FieldIdentifier'] = 'phasediff'
    spec['01']['fmap'][2]['metadata']['B0FieldIdentifier'] = 'epi'
    spec['01']['fmap'][3]['metadata']['B0FieldIdentifier'] = 'epi'

    generate_bids_skeleton(bids_dir, spec)
    layout = bids.BIDSLayout(bids_dir)
    _ = find_estimators(layout=layout, subject='01')

    bold_files = sorted(
        layout.get(suffix='bold', task='rest', extension='.nii.gz', return_type='file')
    )

    # Always get an iterable; don't care if it's a list or tuple
    assert get_estimator(layout, bold_files[0]) == ['epi', 'phasediff']
    assert get_estimator(layout, bold_files[1]) == ('epi',)


@pytest.mark.parametrize('ignore_fieldmaps', [True, False])
@pytest.mark.parametrize('ignore_medic', [True, False])
def test_map_fieldmap_estimation_medic(tmp_path, ignore_medic, ignore_fieldmaps):
    """MEDIC estimators are discovered unless MEDIC or all fieldmaps are ignored."""
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(bids_dir, get_layout('medic'))
    layout = bids.BIDSLayout(bids_dir)
    bold_data = [
        sorted(
            layout.get(
                subject='01',
                suffix='bold',
                part='mag',
                extension='.nii.gz',
                return_type='file',
            ),
            key=lambda f: layout.get_metadata(f)['EchoTime'],
        )
    ]

    estimators, _ = map_fieldmap_estimation(
        layout=layout,
        subject_id='01',
        session_id=None,
        bold_data=bold_data,
        ignore_fieldmaps=ignore_fieldmaps,
        ignore_medic=ignore_medic,
        use_syn=False,
        force_syn=False,
        filters=None,
    )

    assert any(est.is_dynamic for est in estimators) is (not ignore_medic and not ignore_fieldmaps)


@pytest.mark.parametrize('bold_coreg_level', ['run', 'session', 'subject'])
@pytest.mark.parametrize('layout_id', ['no_session', 'single_session', 'homogeneous_sessions'])
@pytest.mark.parametrize('subject_anatomical_reference', ['first-lex', 'sessionwise', 'unbiased'])
def test_fmriprep_wf_builds(
    bids_root_factory, layout_id, subject_anatomical_reference, bold_coreg_level
):
    if bold_coreg_level == 'subject' and subject_anatomical_reference == 'sessionwise':
        pytest.skip('`subject` coregistration is rejected with sessionwise anatomical reference')
    if layout_id == 'no_session' and subject_anatomical_reference == 'sessionwise':
        pytest.skip('sessionwise anatomical reference requires sessions')
    bids_dir = bids_root_factory(layout_id)
    with mock_config(bids_dir=bids_dir):
        config.workflow.subject_anatomical_reference = subject_anatomical_reference
        config.workflow.bold_coreg_level = bold_coreg_level
        config._create_processing_groups()
        assert init_fmriprep_wf()


@pytest.mark.parametrize(
    ('subject_anatomical_reference', 'session_label', 'expected'),
    [
        ('first-lex', None, [('01', None)]),
        # Requested sessions are sorted and deduplicated
        ('first-lex', ['func1', 'anat', 'func1'], [('01', ['anat', 'func1'])]),
        # Requested sessions may only exist in precomputed derivatives
        ('first-lex', ['func1', 'func9'], [('01', ['func1', 'func9'])]),
        ('sessionwise', None, [('01', 'anat'), ('01', 'func1'), ('01', 'func2')]),
        ('sessionwise', ['func1'], [('01', 'func1')]),
    ],
)
def test_processing_groups(
    bids_root_factory, monkeypatch, subject_anatomical_reference, session_label, expected
):
    with mock_config(bids_dir=bids_root_factory('heterogeneous_sessions')):
        config.workflow.subject_anatomical_reference = subject_anatomical_reference
        monkeypatch.setattr(config.execution, 'session_label', session_label)
        assert config._create_processing_groups() == expected


@pytest.mark.parametrize(
    ('layout_id', 'session_label', 'match'),
    [
        ('heterogeneous_sessions', ['func1', 'func9'], 'func9 not found for subject 01'),
        ('no_session', None, 'no sessions were found for subject 01'),
    ],
    ids=['missing_session', 'no_session'],
)
def test_processing_groups_sessionwise_error(
    bids_root_factory, monkeypatch, layout_id, session_label, match
):
    with mock_config(bids_dir=bids_root_factory(layout_id)):
        config.workflow.subject_anatomical_reference = 'sessionwise'
        monkeypatch.setattr(config.execution, 'session_label', session_label)
        with pytest.raises(RuntimeError, match=match):
            config._create_processing_groups()


def _fs_subject_id(wf, base_dir):
    """Run the FreeSurfer subject ID nodes, mirroring their workflow connections."""
    subwf = wf.__class__(name=f'{wf.name}_fs_id', base_dir=str(base_dir))

    src_anat = wf.get_node('source_anatomical')
    bids_info = wf.get_node('bids_info')

    subwf.connect([
        (wf.get_node('bidssrc'), src_anat, [('out_dict', 'bids_info')]),
        (src_anat, bids_info, [('source_file', 'in_file')]),
        (bids_info, wf.get_node('create_fs_id'), [
            ('subject', 'subject_id'),
            ('session', 'session_id'),
        ]),
    ])  # fmt:skip

    res = subwf.run()
    nodes = {node.name: node for node in res.nodes}
    return nodes['create_fs_id'].result.outputs.subject_id


@pytest.mark.parametrize(
    'bids_filters',
    [
        None,
        # Regression test for https://github.com/nipreps/fmriprep/issues/3613
        {'bold': {'session': 'func1'}},
    ],
)
def test_session_label_filters_inputs(bids_root_factory, monkeypatch, bids_filters):
    bids_dir = bids_root_factory('heterogeneous_sessions')
    with mock_config(bids_dir=bids_dir):
        monkeypatch.setattr(config.execution, 'bids_filters', bids_filters)
        wf = init_single_subject_wf('01', ['anat', 'func1'])
        subject_data = wf.get_node('bidssrc').inputs.subject_data

    assert subject_data['t1w'] == [
        str(bids_dir / 'sub-01/ses-anat/anat/sub-01_ses-anat_T1w.nii.gz')
    ]
    assert subject_data['bold'] == [
        str(bids_dir / 'sub-01/ses-func1/func/sub-01_ses-func1_task-rest_bold.nii.gz')
    ]


@pytest.mark.parametrize(
    ('deriv_sessions', 'sessions', 'expected'),
    [
        (
            ['anat', 'func2'],
            ['anat', 'func1'],
            'sub-01/ses-anat/anat/sub-01_ses-anat_desc-preproc_T1w.nii.gz',
        ),
        ([None], ['func1'], 'sub-01/anat/sub-01_desc-preproc_T1w.nii.gz'),
    ],
    ids=['session', 'sessionless'],
)
def test_reuse_precomputed_anat(
    bids_root_factory, tmp_path, monkeypatch, deriv_sessions, sessions, expected
):
    # The raw dataset has no anatomical images, so these must come from the derivatives
    deriv_dir = tmp_path / 'smriprep'
    generate_bids_skeleton(
        deriv_dir,
        {
            'dataset_description': {'Name': 'sMRIPrep', 'DatasetType': 'derivative'},
            '01': [
                {'session': session, 'anat': {'desc': 'preproc', 'suffix': 'T1w'}}
                for session in deriv_sessions
            ],
        },
    )

    with mock_config(bids_dir=bids_root_factory('func_only_sessions')):
        monkeypatch.setattr(config.execution, 'derivatives', {'smriprep': deriv_dir})
        wf = init_single_subject_wf('01', sessions)

    precomputed = wf.get_node('source_anatomical').inputs.precomputed
    assert precomputed['images']['t1w_preproc'] == str(deriv_dir / expected)

    # Without a raw T1w image, reports describe the precomputed one
    summary = wf.get_node('summary')
    sources = [
        (src_node.name, src)
        for src_node, _, data in wf._graph.in_edges(summary, data=True)
        for src, dst in data['connect']
        if dst == 't1w'
    ]
    assert sources == [('anat_fit_wf', 'outputnode.t1w_preproc')]


def test_reuse_precomputed_t2w(bids_root_factory, tmp_path, monkeypatch):
    # The raw dataset has no T2w image, so T2w coregistration must use the precomputed one
    deriv_dir = tmp_path / 'smriprep'
    generate_bids_skeleton(
        deriv_dir,
        {
            'dataset_description': {'Name': 'sMRIPrep', 'DatasetType': 'derivative'},
            '01': {
                'anat': [
                    {'desc': 'preproc', 'suffix': 'T1w'},
                    {'desc': 'preproc', 'suffix': 'T2w'},
                ]
            },
        },
    )

    with mock_config(bids_dir=bids_root_factory('func_only_sessions')):
        config.workflow.bold2anat_init = 't2w'
        monkeypatch.setattr(config.execution, 'derivatives', {'smriprep': deriv_dir})
        init_single_subject_wf('01', ['func1'])


@pytest.mark.parametrize(
    ('subject_anatomical_reference', 'expected'),
    [
        ('sessionwise', ['sub-01_ses-post', 'sub-01_ses-pre']),
        ('first-lex', ['sub-01']),
        ('unbiased', ['sub-01']),
    ],
)
def test_freesurfer_subject_id(
    bids_root_factory, tmp_path, subject_anatomical_reference, expected
):
    bids_dir = bids_root_factory('homogeneous_sessions')
    with mock_config(bids_dir=bids_dir):
        config.workflow.subject_anatomical_reference = subject_anatomical_reference
        fs_subject_ids = [
            _fs_subject_id(init_single_subject_wf(subject_id, sessions), tmp_path)
            for subject_id, sessions in config._create_processing_groups()
        ]

    assert fs_subject_ids == expected


def test_collect_from_several_derivative_datasets(bids_root, tmp_path, monkeypatch):
    first = tmp_path / 'first'
    skeleton = deriv_skeleton(['hmc'], run=1)
    skeleton['01'][0]['anat'] = [
        {
            'from': 'MNI152NLin2009cAsym',
            'to': 'T1w',
            'mode': 'image',
            'suffix': 'xfm',
            'extension': '.h5',
        },
    ]
    generate_bids_skeleton(first, skeleton)

    second = tmp_path / 'second'
    skeleton = deriv_skeleton(['run_boldref'], run=1)
    skeleton['01'][0]['anat'] = [{'desc': 'preproc', 'suffix': 'T1w'}]
    generate_bids_skeleton(second, skeleton)

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.execution, 'derivatives', {'first': first, 'second': second})
        wf = init_single_subject_wf('01')

    run = 'sub-01_task-rest_run-1'
    anat = wf.get_node('source_anatomical').inputs.precomputed
    assert anat['images']['t1w_preproc'] == str(
        second / 'sub-01/anat/sub-01_desc-preproc_T1w.nii.gz'
    )
    assert anat['transforms'] == {
        'MNI152NLin2009cAsym': {
            'reverse': str(
                first / 'sub-01/anat/sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5'
            ),
        },
    }
    bold_fit = 'bold_fit_task_rest_run_1_wf'
    assert wf.get_node(f'{bold_fit}.hmc_buffer').inputs.hmc_xforms == str(
        first / f'sub-01/func/{run}_from-orig_to-run_mode-image_desc-hmc_xfm.txt'
    )
    assert wf.get_node(f'{bold_fit}.regref_buffer').inputs.boldref == str(
        second / f'sub-01/func/{run}_space-run_boldref.nii.gz'
    )


def _fieldmap_bids(tmp_path):
    spec = get_layout('no_session')
    spec['01']['fmap'][0]['metadata']['IntendedFor'] = 'func/sub-01_task-rest_run-2_bold.nii.gz'
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(bids_dir, spec)
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for img_path in bids_dir.glob('sub-01/*/*.nii.gz'):
        img.to_filename(img_path)
    return bids_dir


@pytest.mark.parametrize(
    ('magnitude', 'desc'), [('magnitude', 'magnitude'), ('magnitude_epi', 'epi')]
)
def test_reuse_precomputed_fieldmap(tmp_path, monkeypatch, magnitude, desc):
    bids_dir = _fieldmap_bids(tmp_path)
    deriv_dir = write_derivatives(tmp_path / 'derivatives', ['fieldmap', 'coeffs', magnitude])

    with mock_config(bids_dir=bids_dir):
        monkeypatch.setattr(config.execution, 'derivatives', {'sdcflows': deriv_dir})
        wf = init_single_subject_wf('01')

    # The estimator ID is sanitized to find its derivatives
    fmap = deriv_dir / 'sub-01' / 'fmap'
    assert wf.get_node('fmap_id_merge').inputs.in1 == ['auto_00000']
    assert wf.get_node('sdc_method_merge').inputs.in1 == ['precomputed']
    assert wf.get_node('fmap_ref_merge').inputs.in1 == [
        str(fmap / f'sub-01_fmapid-auto00000_desc-{desc}_fieldmap.nii.gz')
    ]
    assert wf.get_node('fmap_coeff_merge').inputs.in1 == [
        [str(fmap / 'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz')]
    ]


def _medic_bids(tmp_path):
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(bids_dir, get_layout('medic'))
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for img_path in bids_dir.glob('sub-01/*/*.nii.gz'):
        img.to_filename(img_path)
    return bids_dir


def _edges(wf, src, dst):
    """Return the ``(source_field, destination_field)`` connections from src to dst."""
    return [
        conn
        for u, v, data in wf._graph.edges(data=True)
        if u is src and v is dst
        for conn in data['connect']
    ]


def test_single_subject_wf_medic(tmp_path, monkeypatch):
    from niworkflows import data as nwdata

    bids_dir = _medic_bids(tmp_path)
    with mock_config(bids_dir=bids_dir):
        # Two echoes are fewer than multi-echo processing needs: process the first
        monkeypatch.setattr(config.execution, 'echo_idx', 1)
        wf = init_single_subject_wf('01')

    def get_one(prefix):
        nodes = [n for n in wf._graph.nodes if n.name.startswith(prefix)]
        assert len(nodes) == 1, prefix
        return nodes[0]

    fmap_select = get_one('fmap_select_')
    bold_fit = get_one('bold_fit_')
    reports = get_one('func_fit_reports_')

    # The MEDIC fieldmap reaches the fit workflow through the estimator-keyed selector
    assert 'fmap' in fmap_select.inputs.copyable_trait_names()
    assert ('fmap', 'inputnode.fmap') in _edges(wf, fmap_select, bold_fit)

    # The report's fieldmap reference is the HMC boldref, on the BOLD grid, so the
    # run-to-fieldmap transform is the identity
    assert ('outputnode.hmc_boldref', 'inputnode.fmap_ref') in _edges(wf, bold_fit, reports)
    assert ('outputnode.sdc_boldref', 'inputnode.fmap_ref') not in _edges(wf, bold_fit, reports)
    assert ('fmap_ref', 'inputnode.fmap_ref') not in _edges(wf, fmap_select, reports)
    assert reports.get_node('inputnode').inputs.run2fmap_xfm == str(
        nwdata.load('itkIdentityTransform.txt')
    )


def test_reuse_precomputed_medic_fieldmap(tmp_path, monkeypatch):
    bids_dir = _medic_bids(tmp_path)
    # A dynamic fieldmap has no coefficients
    deriv_dir = write_derivatives(
        tmp_path / 'derivatives', ['fieldmap', 'magnitude'], fmapid='medicrun1'
    )

    with mock_config(bids_dir=bids_dir):
        monkeypatch.setattr(config.execution, 'echo_idx', 1)
        monkeypatch.setattr(config.execution, 'derivatives', {'sdcflows': deriv_dir})
        wf = init_single_subject_wf('01')

    fmap = deriv_dir / 'sub-01' / 'fmap'
    assert wf.get_node('fmap_id_merge').inputs.in1 == ['medicrun1']
    assert wf.get_node('fmap_coeff_merge').inputs.in1 == [None]
    assert wf.get_node('fmap_merge').inputs.in1 == [
        str(fmap / 'sub-01_fmapid-medicrun1_desc-preproc_fieldmap.nii.gz')
    ]


def test_reuse_precomputed_fieldmap_by_session(tmp_path, monkeypatch):
    # Each session's estimator gets the same ID, so each session's derivatives must be kept apart
    spec = get_layout('homogeneous_sessions')
    for session in spec['01']:
        ses = session['session']
        session['fmap'][0]['metadata']['IntendedFor'] = (
            f'ses-{ses}/func/sub-01_ses-{ses}_task-rest_run-2_bold.nii.gz'
        )
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(bids_dir, spec)
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for img_path in bids_dir.glob('sub-01/*/*/*.nii.gz'):
        img.to_filename(img_path)

    groups = ['fieldmap', 'coeffs', 'magnitude']
    deriv_dir = write_derivatives(tmp_path / 'derivatives', groups, session='pre')
    write_derivatives(deriv_dir, groups, session='post')

    with mock_config(bids_dir=bids_dir):
        monkeypatch.setattr(config.execution, 'derivatives', {'sdcflows': deriv_dir})
        wf = init_single_subject_wf('01', ['pre'])

    fmap = deriv_dir / 'sub-01' / 'ses-pre' / 'fmap'
    assert wf.get_node('sdc_method_merge').inputs.in1 == ['precomputed']
    assert wf.get_node('fmap_ref_merge').inputs.in1 == [
        str(fmap / 'sub-01_ses-pre_fmapid-auto00000_desc-magnitude_fieldmap.nii.gz')
    ]


def test_reuse_precomputed_fieldmap_from_another_session(tmp_path, monkeypatch):
    # A B0FieldIdentifier estimator from one session may serve BOLD runs of another
    spec = get_layout('homogeneous_sessions')
    for raw in spec['01']:
        if raw['session'] == 'pre':
            for fmap in raw['fmap']:
                if fmap['suffix'] == 'epi':
                    fmap['metadata']['B0FieldIdentifier'] = 'pepolar'
        for func in raw['func']:
            func['metadata']['B0FieldSource'] = 'pepolar'
    bids_dir = tmp_path / 'bids'
    generate_bids_skeleton(bids_dir, spec)
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    for img_path in bids_dir.glob('sub-01/*/*/*.nii.gz'):
        img.to_filename(img_path)

    deriv_dir = write_derivatives(
        tmp_path / 'derivatives',
        ['fieldmap', 'coeffs', 'magnitude'],
        session='pre',
        fmapid='pepolar',
    )

    with mock_config(bids_dir=bids_dir):
        monkeypatch.setattr(config.execution, 'derivatives', {'sdcflows': deriv_dir})
        wf = init_single_subject_wf('01', ['post'])

    fmap = deriv_dir / 'sub-01' / 'ses-pre' / 'fmap'
    assert wf.get_node('fmap_id_merge').inputs.in1 == ['pepolar']
    assert wf.get_node('sdc_method_merge').inputs.in1 == ['precomputed']
    assert wf.get_node('fmap_ref_merge').inputs.in1 == [
        str(fmap / 'sub-01_ses-pre_fmapid-pepolar_desc-magnitude_fieldmap.nii.gz')
    ]


@pytest.mark.xfail(reason='incomplete precomputed fieldmaps are not supported')
def test_reuse_incomplete_precomputed_fieldmap(tmp_path, monkeypatch):
    bids_dir = _fieldmap_bids(tmp_path)
    deriv_dir = write_derivatives(tmp_path / 'derivatives', ['fieldmap', 'magnitude'])

    with mock_config(bids_dir=bids_dir):
        monkeypatch.setattr(config.execution, 'derivatives', {'sdcflows': deriv_dir})
        wf = init_single_subject_wf('01')

    # Without coefficients, the fieldmap is estimated instead
    assert wf.get_node('fmap_id_merge').inputs.in1 != ['auto_00000']


### Precomputed coregistration tests

# BOLD series in each session of the test layouts
COREG_RUNS = [('nback', None), ('rest', 1), ('rest', 2)]


def write_precomputed_coreg(
    deriv_dir: Path, include: list[str], session: str | None = None
) -> Path:
    """Write derivatives for the given coreg stages."""
    per_run = [group for group in include if group.startswith('run')]
    write_derivatives(
        deriv_dir, [group for group in include if group not in per_run], session=session
    )
    for task, run in COREG_RUNS:
        write_derivatives(deriv_dir, per_run, session=session, task=task, run=run)

    return deriv_dir


def has(node_names: list[str], stage: str) -> bool:
    """Check if any node name starts with the given stage."""
    return any(name.split('.')[1].startswith(stage) for name in node_names)


def found(deriv_dir: Path, pattern: str) -> list[str]:
    """Find files matching a pattern in the derivatives directory."""
    return sorted(str(path) for path in deriv_dir.rglob(pattern))


@pytest.mark.parametrize('include', [[], ['run2anat']], ids=['none', 'run2anat'])
def test_reuse_precomputed_run_coreg(bids_root_factory, tmp_path, monkeypatch, include):
    """Precomputed coregistration derivatives skip the stages that would compute them."""
    deriv_dir = write_precomputed_coreg(tmp_path / 'derivatives', include, session='pre')

    with mock_config(bids_dir=bids_root_factory('single_session')):
        config.workflow.bold_coreg_level = 'run'
        monkeypatch.setattr(config.execution, 'derivatives', {'fmriprep': deriv_dir})
        wf = init_single_subject_wf('01')

    coreg_nodes = [name for name in wf.list_node_names() if name.startswith('bold_anat_coreg_')]
    coreg_wfs = sorted({name.split('.')[0] for name in coreg_nodes})

    n_regs = len(COREG_RUNS)
    assert len(coreg_wfs) == n_regs

    assert has(coreg_nodes, 'boldref_reg_') ^ ('run2anat' in include)
    assert not has(coreg_nodes, 'bold_template_wf')

    template2anat = [wf.get_node(f'{name}.merge_template2anat').inputs.in1 for name in coreg_wfs]
    assert sorted(template2anat, key=str) == (
        found(deriv_dir, '*_from-run_to-T1w_*') if 'run2anat' in include else [Undefined] * n_regs
    )

    # The workflow can be run, not only built
    generate_expanded_graph(wf._create_flat_graph())


@pytest.mark.parametrize(
    ('level', 'include'),
    [
        (level, (*run2level, *boldref, *level2anat))
        for level in ('session', 'subject')
        for run2level in ([], [f'run2{level}'])
        for boldref in ([], [f'{level}_boldref'])
        for level2anat in ([], [f'{level}2anat'])
    ],
    ids=lambda value: ('+'.join(value) or 'none') if isinstance(value, tuple) else value,
)
def test_reuse_precomputed_template_coreg(
    bids_root_factory, tmp_path, monkeypatch, level, include
):
    """Precomputed coregistration derivatives skip the stages that would compute them."""
    deriv_dir = write_precomputed_coreg(tmp_path / 'derivatives', include, session='pre')

    with mock_config(bids_dir=bids_root_factory('single_session')):
        config.workflow.bold_coreg_level = level
        monkeypatch.setattr(config.execution, 'derivatives', {'fmriprep': deriv_dir})
        wf = init_single_subject_wf('01')

    coreg_nodes = [name for name in wf.list_node_names() if name.startswith('bold_anat_coreg_')]
    [coreg_wf] = {name.split('.')[0] for name in coreg_nodes}

    # Basic facts
    have_run2template = f'run2{level}' in include
    have_boldref = f'{level}_boldref' in include
    have_template2anat = f'{level}2anat' in include

    # Reuse logic
    # A boldref without transforms would require a batch of registrations;
    # simpler (for now) to regenerate the boldref if transforms are missing.
    reuse_boldref = have_boldref and have_run2template
    # A full transform chain is usable, independent of whether a template is present.
    reuse_template2anat = have_template2anat and have_run2template
    assert has(coreg_nodes, 'boldref_reg_') ^ reuse_template2anat

    # Template generation produces run2template transforms
    assert has(coreg_nodes, 'bold_template_wf') ^ have_run2template

    # Found transforms will be populated in subworkflows if reused
    [template2anat_xfm] = (
        found(deriv_dir, f'*_from-{level}_to-T1w_*') if reuse_template2anat else [Undefined]
    )

    # Existing transforms can regenerate a final template
    assert has(coreg_nodes, 'reconstruct_template') == (have_run2template and not reuse_boldref)

    template_buffer = wf.get_node(f'{coreg_wf}.template_buffer').inputs
    reg_buffer = wf.get_node(f'{coreg_wf}.reg_buffer').inputs

    assert template_buffer.run2template_xfms == (
        found(deriv_dir, f'*_from-run_to-{level}_*') if have_run2template else Undefined
    )
    # Populated based on presence; overridden by a workflow connection if not reused
    assert [template_buffer.boldref] == (
        found(deriv_dir, f'*_space-{level}_boldref.nii.gz') if have_boldref else [Undefined]
    )
    assert reg_buffer.template2anat_xfm == template2anat_xfm

    # The workflow can be run, not only built
    generate_expanded_graph(wf._create_flat_graph())


### /Precomputed coregistration tests

### Precomputed surfaces tests

# Every anatomical derivative that sMRIPrep would otherwise read from a FreeSurfer subject
PRECOMPUTED_ANAT = [
    {'desc': 'preproc', 'suffix': 'T1w'},
    {'desc': 'preproc', 'suffix': 'T2w'},
    {'desc': 'brain', 'suffix': 'mask'},
    {'desc': 'ribbon', 'suffix': 'mask'},
    {'suffix': 'dseg'},
    *({'label': label, 'suffix': 'probseg'} for label in ('GM', 'WM', 'CSF')),
    *(
        {'from': src, 'to': dst, 'mode': 'image', 'suffix': 'xfm', 'extension': ext}
        for src, dst, ext in (
            ('T1w', 'MNI152NLin2009cAsym', '.h5'),
            ('MNI152NLin2009cAsym', 'T1w', '.h5'),
            ('T1w', 'fsnative', '.txt'),
            ('fsnative', 'T1w', '.txt'),
        )
    ),
    *(
        {'hemi': hemi, **entities}
        for hemi in ('L', 'R')
        for entities in (
            *(
                {'suffix': surf, 'extension': '.surf.gii'}
                for surf in ('white', 'pial', 'midthickness', 'sphere')
            ),
            {'space': 'fsaverage', 'desc': 'reg', 'suffix': 'sphere', 'extension': '.surf.gii'},
            {'space': 'fsLR', 'desc': 'reg', 'suffix': 'sphere', 'extension': '.surf.gii'},
            {'space': 'fsLR', 'desc': 'msmsulc', 'suffix': 'sphere', 'extension': '.surf.gii'},
            *(
                {'suffix': metric, 'extension': '.shape.gii'}
                for metric in ('thickness', 'sulc', 'curv')
            ),
            {'desc': 'cortex', 'suffix': 'mask', 'extension': '.label.gii'},
        )
    ),
]


def _precomputed_anat(path):
    description = {'Name': 'anat', 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}
    generate_bids_skeleton(
        path, {'dataset_description': description, '01': [{'anat': PRECOMPUTED_ANAT}]}
    )
    return path


def _fs_subject(path):
    """Create the files of a reconstructed FreeSurfer subject that fMRIPrep reads."""
    surfaces = ('white', 'pial', 'sphere.reg', 'inflated', 'curv', 'thickness')
    for name in (
        'mri/orig.mgz',
        'mri/aseg.mgz',
        'mri/aparc+aseg.mgz',
        *(f'surf/{hemi}.{surf}' for hemi in ('lh', 'rh') for surf in surfaces),
    ):
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).touch()


@pytest.mark.parametrize('fs_subject', [False, True])
def test_precomputed_surfaces(bids_root, tmp_path, monkeypatch, fs_subject):
    """Without a FreeSurfer subject nothing reads one; an existing subject is still used."""
    subjects_dir = tmp_path / 'freesurfer'
    subjects_dir.mkdir()
    if fs_subject:
        _fs_subject(subjects_dir / 'sub-01')

    with mock_config(bids_dir=bids_root):
        deriv_dir = _precomputed_anat(tmp_path / 'anat')
        monkeypatch.setattr(config.execution, 'derivatives', {'anat': deriv_dir})
        monkeypatch.setattr(config.execution, 'fs_subjects_dir', subjects_dir)
        monkeypatch.setattr(config.execution, 'output_spaces', 'MNI152NLin2009cAsym:res-2')
        # FreeSurfer-derived outputs are only written at the full level
        monkeypatch.setattr(config.workflow, 'level', 'full')
        config.init_spaces()
        wf = init_single_subject_wf('01')

    nodes = wf.list_node_names()
    # All derivatives are precomputed, so recon-all is skipped either way
    assert not any(node.endswith('surface_recon_wf.autorecon1') for node in nodes)
    assert any(node.startswith('surface_derivatives_wf.') for node in nodes) is fs_subject
    method = 'bbreg_wf' if fs_subject else 'fsl_bbr_wf'
    assert any(f'.{method}.' in node for node in nodes)

    # The summary only inspects a FreeSurfer subject that exists
    summary = wf.get_node('summary')
    fields = {
        dest for *_, data in wf._graph.in_edges(summary, data=True) for _, dest in data['connect']
    }
    assert ('subjects_dir' in fields) is fs_subject
    # Nor does the participant take a subjects directory without one, so that
    # init_fmriprep_wf does not copy fsaverage into the outputs
    assert (wf.get_node('inputnode') is not None) is fs_subject

    generate_expanded_graph(wf._create_flat_graph())


def test_precomputed_surfaces_fs_spaces(bids_root, tmp_path, monkeypatch):
    """fsnative and fsaverage outputs fail early without a FreeSurfer subject."""
    with mock_config(bids_dir=bids_root):
        deriv_dir = _precomputed_anat(tmp_path / 'anat')
        monkeypatch.setattr(config.execution, 'derivatives', {'anat': deriv_dir})
        monkeypatch.setattr(config.execution, 'fs_subjects_dir', tmp_path / 'freesurfer')
        # The test configuration requests fsaverage spaces
        assert config.workflow.spaces.get_fs_spaces()
        with pytest.raises(RuntimeError, match='require a FreeSurfer subject'):
            init_single_subject_wf('01')


@pytest.mark.parametrize('curv', [True, False])
def test_precomputed_surfaces_cifti_curv(bids_root, tmp_path, monkeypatch, curv):
    """Without a FreeSurfer subject, CIFTI morphometrics use the precomputed curvature."""
    with mock_config(bids_dir=bids_root):
        deriv_dir = _precomputed_anat(tmp_path / 'anat')
        curv_files = sorted(deriv_dir.glob('sub-01/anat/*_curv.shape.gii'))
        assert len(curv_files) == 2
        if not curv:
            for path in curv_files:
                path.unlink()
        monkeypatch.setattr(config.execution, 'derivatives', {'anat': deriv_dir})
        monkeypatch.setattr(config.execution, 'fs_subjects_dir', tmp_path / 'freesurfer')
        monkeypatch.setattr(config.execution, 'output_spaces', 'MNI152NLin2009cAsym:res-2')
        monkeypatch.setattr(config.workflow, 'level', 'full')
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        config.init_spaces()
        if not curv:
            with pytest.raises(RuntimeError, match='require curvature'):
                init_single_subject_wf('01')
            return
        wf = init_single_subject_wf('01')

    hcp_morphometrics_wf = wf.get_node('hcp_morphometrics_wf')
    assert hcp_morphometrics_wf.inputs.inputnode.curv == [str(path) for path in curv_files]


### /Precomputed surfaces tests
