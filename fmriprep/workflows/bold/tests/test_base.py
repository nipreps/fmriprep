from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nipype.pipeline.engine.utils import generate_expanded_graph
from niworkflows.interfaces.confounds import FSLMotionParams
from niworkflows.utils.testing import generate_bids_skeleton

from .... import config
from ....interfaces.confounds import AFNIMotionParams
from ....utils.misc import estimate_bold_mem_usage
from ...tests import mock_config
from ...tests.layouts import get_layout
from ..base import init_bold_apply_wf


@pytest.fixture(scope='module', autouse=True)
def _quiet_logger():
    import logging

    logger = logging.getLogger('nipype.workflow')
    old_level = logger.getEffectiveLevel()
    logger.setLevel(logging.ERROR)
    yield
    logger.setLevel(old_level)


@pytest.fixture(scope='module')
def bids_root(tmp_path_factory):
    base = tmp_path_factory.mktemp('boldbase')
    bids_dir = base / 'bids'
    generate_bids_skeleton(bids_dir, get_layout('no_session'))
    return bids_dir


@pytest.mark.parametrize('task', ['rest', 'nback'])
@pytest.mark.parametrize('fieldmap_id', ['phasediff', None])
@pytest.mark.parametrize('freesurfer', [False, True])
@pytest.mark.parametrize('level', ['resampling', 'full'])
@pytest.mark.parametrize('bold2anat_init', ['t1w', 't2w'])
def test_bold_apply_wf(
    bids_root: Path,
    tmp_path: Path,
    task: str,
    fieldmap_id: str | None,
    freesurfer: bool,
    level: str,
    bold2anat_init: str,
):
    """Test as many combinations of input configurations as possible."""
    output_dir = tmp_path / 'output'
    output_dir.mkdir()

    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))

    if task == 'rest':
        bold_series = [
            str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz'),
        ]
        sbref = str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_sbref.nii.gz')
    elif task == 'nback':
        bold_series = [
            str(bids_root / 'sub-01' / 'func' / f'sub-01_task-nback_echo-{i}_bold.nii.gz')
            for i in range(1, 4)
        ]
        sbref = str(bids_root / 'sub-01' / 'func' / 'sub-01_task-nback_echo-1_sbref.nii.gz')

    # The workflow will attempt to read file headers
    for path in bold_series:
        img.to_filename(path)
    img.to_filename(sbref)

    with mock_config(bids_dir=bids_root):
        config.workflow.bold2anat_init = bold2anat_init
        config.workflow.level = level
        config.workflow.run_reconall = freesurfer
        wf = init_bold_apply_wf(
            bold_series=bold_series,
            fieldmap_id=fieldmap_id,
        )

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)


@pytest.mark.parametrize(
    ('hmc_method', 'interface'),
    [('mcflirt', FSLMotionParams), ('3dvolreg', AFNIMotionParams)],
)
def test_bold_apply_wf_hmc_method(bids_root, monkeypatch, hmc_method, interface):
    """The motion parameters, and their sidecar, follow the head-motion estimator."""
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    bold_series = [str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img.to_filename(bold_series[0])
    img.to_filename(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_sbref.nii.gz')

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'level', 'full')
        monkeypatch.setattr(config.workflow, 'hmc_method', hmc_method)
        wf = init_bold_apply_wf(bold_series=bold_series)

    motion_params = wf.get_node('bold_confounds_wf.motion_params')
    assert isinstance(motion_params.interface, interface)
    metadata = wf.get_node('bold_confounds_wf.merge_confound_metadata').inputs.in2
    assert 'left-right' in metadata['trans_x']['Description']
    assert metadata['trans_x']['Method'] == hmc_method


@pytest.mark.parametrize('level', ['resampling', 'full'])
def test_bold_apply_wf_confounds_level(bids_root, monkeypatch, level):
    """Cheap confounds are written at every level; CompCor only at full."""
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    bold_series = [str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img.to_filename(bold_series[0])
    img.to_filename(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_sbref.nii.gz')

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'level', level)
        wf = init_bold_apply_wf(bold_series=bold_series)

    assert wf.get_node('bold_confounds_wf') is not None
    assert wf.get_node('ds_confounds') is not None
    assert wf.get_node('bold_confound_masks_wf') is not None
    assert wf.get_node('merge_confounds') is not None
    assert (wf.get_node('bold_compcor_wf') is not None) == (level == 'full')
    reportlet = wf.get_node('bold_confounds_wf.ds_report_conf_corr')
    assert reportlet.inputs.base_directory
    if level == 'resampling':
        desc = wf.visit_desc()
        assert '0.99' in desc
        assert 'CompCor' not in desc
    else:
        desc = wf.visit_desc()
        order = [
            desc.find(text)
            for text in (
                'For confound estimation, CSF, WM',
                'Several confounding time-series',
                'a set of physiological regressors',
            )
        ]
        assert -1 not in order
        assert order == sorted(order)


@pytest.mark.parametrize(
    ('fieldmap_id', 'dynamic_fieldmap'), [('phasediff', False), ('medic', True)]
)
def test_bold_apply_dynamic_sources(bids_root, monkeypatch, fieldmap_id, dynamic_fieldmap):
    """Outputs cite the MEDIC fieldmap, or the run-to-fieldmap transform, as a source.

    Resampling always receives ``run2fmap_xfm``, never the fieldmap in its place.
    """
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    bold_series = [str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img.to_filename(bold_series[0])
    img.to_filename(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_sbref.nii.gz')

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'level', 'full')
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        monkeypatch.setattr(config.execution, 'output_spaces', 'func T1w MNI152NLin2009cAsym')
        config.init_spaces()
        wf = init_bold_apply_wf(
            bold_series=bold_series,
            fieldmap_id=fieldmap_id,
            dynamic_fieldmap=dynamic_fieldmap,
        )

    def edges(name):
        data = wf._graph.get_edge_data(wf.get_node('inputnode'), wf.get_node(name))
        return {edge for edge in data['connect'] if edge[1] == 'inputnode.run2fmap_xfm'}

    source = ('fmap', 'inputnode.run2fmap_xfm')
    xfm = ('run2fmap_xfm', 'inputnode.run2fmap_xfm')
    for name in ('ds_bold_native_wf', 'ds_bold_t1_wf', 'ds_bold_std_wf'):
        assert edges(name) == ({source} if dynamic_fieldmap else {xfm})
    for name in ('bold_anat_wf', 'bold_std_wf', 'bold_MNI6_wf'):
        assert edges(name) == {xfm}


def test_bold_apply_wf_ds_bold_mem_gb(bids_root, monkeypatch):
    """Worker-pool ds_bold datasinks declare memory estimates matching the BOLD series."""
    img = nb.Nifti1Image(np.zeros((32, 32, 32, 200), dtype=np.uint8), np.eye(4))
    bold_series = [str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img.to_filename(bold_series[0])
    img.to_filename(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_sbref.nii.gz')
    estimate_bold_mem_usage.cache_clear()
    _, expected_mem_gb = estimate_bold_mem_usage(bold_series[0])
    assert expected_mem_gb['filesize'] > config.DEFAULT_MEMORY_MIN_GB

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'level', 'full')
        monkeypatch.setattr(config.execution, 'output_spaces', 'func T1w MNI152NLin2009cAsym')
        config.init_spaces()
        wf = init_bold_apply_wf(bold_series=bold_series)

    assert wf.get_node('ds_bold_native_wf.ds_bold').mem_gb == pytest.approx(
        expected_mem_gb['filesize']
    )
    assert wf.get_node('ds_bold_t1_wf.ds_bold').mem_gb == pytest.approx(
        expected_mem_gb['resampled']
    )
    assert wf.get_node('ds_bold_std_wf.ds_bold').mem_gb == pytest.approx(
        expected_mem_gb['resampled']
    )
    assert wf.get_node('ds_bold_t1_wf.ds_bold').mem_gb == pytest.approx(
        wf.get_node('bold_anat_wf.resample').mem_gb
    )
    assert wf.get_node('ds_bold_std_wf.ds_bold').mem_gb == pytest.approx(
        wf.get_node('bold_std_wf.resample').mem_gb
    )
