import logging
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nipype.pipeline.engine.utils import generate_expanded_graph
from niworkflows.utils.testing import generate_bids_skeleton

from .... import config
from ....utils.bids import collect_func_derivatives, dismiss_echo, extract_entities
from ....utils.testing import write_derivatives
from ...tests import mock_config
from ...tests.layouts import get_layout
from ..apply import init_bold_volumetric_resample_wf
from ..fit import (
    _early_mean_series,
    _mean_series,
    _select_volume,
    get_sbrefs,
    init_bold_fit_wf,
    init_bold_native_wf,
)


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
    base = tmp_path_factory.mktemp('boldfit')
    bids_dir = base / 'bids'
    generate_bids_skeleton(bids_dir, get_layout('no_session'))
    return bids_dir


def test_get_sbrefs_rejects_missing_echo_time(caplog):
    """SBRefs without EchoTime metadata should be dropped with a warning."""
    bold_files = [
        '/bids/sub-01/func/sub-01_task-rest_run-01_echo-1_bold.nii.gz',
        '/bids/sub-01/func/sub-01_task-rest_run-01_echo-2_bold.nii.gz',
    ]
    sbref_files = [
        '/bids/sub-01/func/sub-01_task-rest_run-01_echo-2_sbref.nii.gz',
        '/bids/sub-01/func/sub-01_task-rest_run-01_echo-1_sbref.nii.gz',
    ]

    class Layout:
        def get(self, **_entities):
            return list(sbref_files)

        def get_metadata(self, fname):
            return {'EchoTime': 0.01} if fname.endswith('echo-1_sbref.nii.gz') else {}

    logger = logging.getLogger('nipype.workflow')
    old_propagate = logger.propagate
    logger.propagate = True
    with caplog.at_level(logging.WARNING, logger='nipype.workflow'):
        found = get_sbrefs(bold_files, {}, Layout())
    logger.propagate = old_propagate

    assert found == ['/bids/sub-01/func/sub-01_task-rest_run-01_echo-1_sbref.nii.gz']
    assert 'Dropping SBRef without EchoTime metadata' in caplog.text


def test_get_sbrefs_preserves_single_missing_echo_time():
    """A single SBRef without EchoTime should still be returned."""
    bold_files = ['/bids/sub-01/func/sub-01_task-rest_run-01_bold.nii.gz']
    sbref_file = '/bids/sub-01/func/sub-01_task-rest_run-01_sbref.nii.gz'

    class Layout:
        def get(self, **_entities):
            return [sbref_file]

        def get_metadata(self, _fname):
            return {}

    found = get_sbrefs(bold_files, {}, Layout())

    assert found == [sbref_file]


DERIV_GROUPS = ['hmc_boldref', 'run_boldref', 'hmc', 'run2fmap']


@pytest.mark.parametrize('task', ['rest', 'nback'])
@pytest.mark.parametrize('fieldmap_id', ['phasediff', 'medic', None])
@pytest.mark.parametrize('group', [None, *DERIV_GROUPS])
@pytest.mark.parametrize('mode', ['include', 'omit'])
def test_bold_fit_precomputes(
    bids_root: Path,
    tmp_path: Path,
    task: str,
    fieldmap_id: str | None,
    group: str | None,
    mode: str,
):
    """Test precomputed inputs one-by-one with a few configurations."""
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
    # Single volume sbref; multi-volume tested in test_base
    img.slicer[:, :, :, 0].to_filename(sbref)

    # Collect precomputed files from a derivatives dataset
    if group is None:
        include = [] if mode == 'include' else DERIV_GROUPS
    else:
        include = [group] if mode == 'include' else [g for g in DERIV_GROUPS if g != group]

    deriv_dir = write_derivatives(
        tmp_path / 'derivatives',
        include,
        task=task,
        run=1 if task == 'rest' else None,
        fmapid=fieldmap_id or 'auto00000',
    )
    for path in deriv_dir.rglob('*.nii.gz'):
        img.to_filename(path)
    for path in deriv_dir.rglob('*.txt'):
        np.savetxt(path, np.eye(4))

    # Mirrors how init_single_subject_wf selects entities before collecting derivatives
    entities = extract_entities(bold_series)
    entities = {k: v for k, v in entities.items() if k not in dismiss_echo(['part'])}
    precomputed = collect_func_derivatives([deriv_dir], entities, fieldmap_id=fieldmap_id)

    with mock_config(bids_dir=bids_root):
        config.workflow.bold2anat_init = 't1w'
        wf = init_bold_fit_wf(
            bold_series=bold_series,
            precomputed=precomputed,
            fieldmap_id=fieldmap_id,
            dynamic_fieldmap=fieldmap_id == 'medic',
            omp_nthreads=1,
        )

    # Precomputed derivatives skip the stages that would produce them
    assert (wf.get_node('hmc_boldref_wf') is None) == ('hmc_boldref' in include)
    assert (wf.get_node('bold_hmc_wf') is None) == ('hmc' in include)
    assert (wf.get_node('ds_run_boldref_wf') is None) == ('run_boldref' in include)
    assert (wf.get_node('fmapreg_wf') is None) == (
        fieldmap_id in (None, 'medic') or 'run2fmap' in include
    )

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)

    if fieldmap_id == 'medic':
        # A dynamic fieldmap is averaged in boldref space, not registered or reconstructed
        node_names = wf.list_node_names()
        assert 'boldref_fmap_series' in node_names
        assert not any(name.startswith(('fmapreg_wf.', 'ds_fmapreg_wf.')) for name in node_names)
        inputnode, series = wf.get_node('inputnode'), wf.get_node('boldref_fmap_series')
        assert ('fmap', 'in_file') in wf._graph.get_edge_data(inputnode, series)['connect']


@pytest.mark.parametrize(('hmc_method', 'node'), [('mcflirt', 'mcflirt'), ('3dvolreg', 'volreg')])
def test_bold_fit_hmc_method(bids_root, monkeypatch, hmc_method, node):
    """--hmc selects the estimator in the head-motion stage."""
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    bold_series = [str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img.to_filename(bold_series[0])
    img.slicer[:, :, :, 0].to_filename(
        bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_sbref.nii.gz'
    )

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'bold2anat_init', 't1w')
        monkeypatch.setattr(config.workflow, 'hmc_method', hmc_method)
        wf = init_bold_fit_wf(bold_series=bold_series, omp_nthreads=1)

    assert wf.get_node(f'bold_hmc_wf.{node}') is not None


@pytest.mark.parametrize('task', ['rest', 'nback'])
@pytest.mark.parametrize('fieldmap_id', ['phasediff', 'medic', None])
@pytest.mark.parametrize('run_stc', [True, False])
def test_bold_native(
    bids_root: Path,
    tmp_path: Path,
    task: str,
    fieldmap_id: str | None,
    run_stc: bool,
):
    output_dir = tmp_path / 'output'
    output_dir.mkdir()

    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))

    if task == 'rest':
        bold_series = [
            str(bids_root / 'sub-01' / 'func' / 'sub-01_task-rest_run-1_bold.nii.gz'),
        ]
    elif task == 'nback':
        bold_series = [
            str(bids_root / 'sub-01' / 'func' / f'sub-01_task-nback_echo-{i}_bold.nii.gz')
            for i in range(1, 4)
        ]

    # The workflow will attempt to read file headers
    for path in bold_series:
        img.to_filename(path)

    with mock_config(bids_dir=bids_root):
        config.workflow.ignore = ['slicetiming'] if not run_stc else []
        wf = init_bold_native_wf(
            bold_series=bold_series,
            fieldmap_id=fieldmap_id,
            dynamic_fieldmap=fieldmap_id == 'medic',
            omp_nthreads=1,
        )

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)

    if fieldmap_id == 'medic':
        # A dynamic fieldmap is passed to the resampler as is, not reconstructed
        assert 'boldref_fmap' not in wf.list_node_names()
        inputnode, boldref_bold = wf.get_node('inputnode'), wf.get_node('boldref_bold')
        assert ('fmap', 'fieldmap') in wf._graph.get_edge_data(inputnode, boldref_bold)['connect']
    elif fieldmap_id:
        assert 'boldref_fmap' in wf.list_node_names()


@pytest.mark.parametrize('jacobian', [True, False])
@pytest.mark.parametrize('dynamic_fieldmap', [True, False])
def test_bold_volumetric_resample_dynamic(dynamic_fieldmap: bool, jacobian: bool):
    """A dynamic fieldmap is passed to the resampler without reconstruction."""
    wf = init_bold_volumetric_resample_wf(
        metadata={'RepetitionTime': 2.0, 'PhaseEncodingDirection': 'j-', 'TotalReadoutTime': 0.03},
        mem_gb={'resampled': 1},
        jacobian=jacobian,
        fieldmap_id='medic' if dynamic_fieldmap else 'phasediff',
        dynamic_fieldmap=dynamic_fieldmap,
    )

    node_names = wf.list_node_names()
    assert ('fmap_recon' in node_names) is not dynamic_fieldmap
    # The gradient of a dynamic fieldmap is estimated by the resampler
    assert ('fmap_grad' in node_names) is (jacobian and not dynamic_fieldmap)
    if dynamic_fieldmap:
        inputnode, resample = wf.get_node('inputnode'), wf.get_node('resample')
        assert ('fmap', 'fieldmap') in wf._graph.get_edge_data(inputnode, resample)['connect']
        assert (resample.inputs.fieldmap_gradient == 'estimate') is jacobian


@pytest.mark.parametrize('jacobian', [True, False])
def test_bold_dynamic_jacobian(bids_root: Path, jacobian: bool):
    """The gradient of a dynamic fieldmap is estimated by the resampler with the Jacobian."""
    func = bids_root / 'sub-01' / 'func'
    bold_series = [str(func / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    img.to_filename(bold_series[0])
    img.slicer[..., 0].to_filename(func / 'sub-01_task-rest_run-1_sbref.nii.gz')

    with mock_config(bids_dir=bids_root):
        config.workflow.bold2anat_init = 't1w'
        native_wf = init_bold_native_wf(
            bold_series=bold_series,
            fieldmap_id='medic',
            dynamic_fieldmap=True,
            jacobian=jacobian,
            omp_nthreads=1,
        )
        fit_wf = init_bold_fit_wf(
            bold_series=bold_series,
            fieldmap_id='medic',
            dynamic_fieldmap=True,
            jacobian=jacobian,
            omp_nthreads=1,
        )

    for wf, grad_name, resample_name in (
        (native_wf, 'fmap_grad', 'boldref_bold'),
        (fit_wf, 'boldref_grad', 'unwarp_boldref'),
    ):
        assert wf.get_node(grad_name) is None
        resample = wf.get_node(resample_name)
        assert (resample.inputs.fieldmap_gradient == 'estimate') is jacobian

    # The averaged field is on the grid of the coregistration reference
    assert fit_wf.get_node('unwarp_boldref').inputs.fieldmap_space == 'source'


@pytest.mark.parametrize('sbref', [True, False])
@pytest.mark.parametrize('jacobian', [True, False])
@pytest.mark.parametrize(
    'medic_boldref', ['mean-field', 'first-field', 'early-field', 'corrected-bold']
)
def test_bold_fit_medic_boldref(
    bids_root: Path, monkeypatch, medic_boldref: str, jacobian: bool, sbref: bool
):
    """--medic-boldref selects how the coregistration reference is corrected."""
    func = bids_root / 'sub-01' / 'func'
    bold_series = [str(func / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    img.to_filename(bold_series[0])
    # A 4D SBRef would add its own reference workflow
    img.slicer[..., :2].to_filename(func / 'sub-01_task-rest_run-1_sbref.nii.gz')

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'bold2anat_init', 't1w')
        monkeypatch.setattr(config.workflow, 'medic_boldref', medic_boldref)
        monkeypatch.setattr(config.workflow, 'ignore', [] if sbref else ['sbref'])
        wf = init_bold_fit_wf(
            bold_series=bold_series,
            fieldmap_id='medic',
            dynamic_fieldmap=True,
            jacobian=jacobian,
            omp_nthreads=1,
        )

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)

    def edge(src, dst):
        return wf._graph.get_edge_data(wf.get_node(src), wf.get_node(dst))['connect']

    fmap_reduce = wf.get_node('boldref_fmap').inputs.function_str
    reducer = {'first-field': '_select_volume', 'early-field': '_early_mean_series'}.get(
        medic_boldref, '_mean_series'
    )
    assert f'def {reducer}(' in fmap_reduce

    corrected = medic_boldref == 'corrected-bold'
    node_names = wf.list_node_names()
    assert ('corrected_bold' in node_names) is corrected
    assert ('unwarp_boldref' in node_names) is not corrected
    # The SBRef is not used for a reference built from the corrected BOLD series
    uses_sbref = sbref and not corrected
    assert any(name.startswith('raw_sbref_wf.') for name in node_names) is uses_sbref
    # An SBRef is registered to the HMC boldref before it is unwarped
    assert any(name.startswith('sbref2hmc_wf.') for name in node_names) is uses_sbref

    # The fieldmap is in the space of the HMC boldref
    assert ('boldref', 'ref_file') in edge('hmcref_buffer', 'boldref_fmap_series')

    if corrected:
        assert ('fmap', 'fieldmap') in edge('inputnode', 'corrected_bold')
        assert ('hmc_xforms', 'transforms') in edge('hmc_buffer', 'corrected_bold')
        assert ('dummy_scans', 'skip_vols') in edge('hmcref_buffer', 'corrected_boldref')
        resample = wf.get_node('corrected_bold')
    else:
        assert ('boldref', 'ref_file') in edge('hmcref_buffer', 'unwarp_boldref')
        resample = wf.get_node('unwarp_boldref')
        # The field is on the grid of the reference being unwarped
        assert resample.inputs.fieldmap_space == 'source'
    assert (resample.inputs.fieldmap_gradient == 'estimate') is jacobian

    if uses_sbref:
        assert ('out_xfm', 'transforms') in edge('sbref2hmc_xfm', 'unwarp_boldref')
        assert ('out_file', 'sdc_boldref') in edge('sbref_hmc', 'outputnode')
        # The field is moved from HMC boldref space onto the grid of the SBRef
        assert ('out_file', 'in_file') in edge('boldref_fmap', 'sbref_fmap')
        assert ('out_xfm', 'transforms') in edge('sbref2hmc_xfm', 'sbref_fmap')
        assert ('outputnode.bias_corrected_file', 'ref_file') in edge(
            'enhance_and_skullstrip_bold_wf', 'sbref_fmap'
        )
        assert wf.get_node('sbref_fmap').inputs.inverse == [True]
        assert ('out_file', 'fieldmap') in edge('sbref_fmap', 'unwarp_boldref')
    else:
        assert ('boldref', 'sdc_boldref') in edge('hmcref_buffer', 'outputnode')
        assert 'sbref_fmap' not in node_names
        if not corrected:
            assert ('out_file', 'fieldmap') in edge('boldref_fmap', 'unwarp_boldref')
    if medic_boldref == 'first-field':
        assert ('dummy_scans', 'index') in edge('hmcref_buffer', 'boldref_fmap')
    if medic_boldref == 'early-field':
        assert ('dummy_scans', 'skip_vols') in edge('hmcref_buffer', 'boldref_fmap')
        assert ('hmc_xforms', 'hmc_xforms') in edge('hmc_buffer', 'boldref_fmap')


def test_select_volume(tmp_path: Path, monkeypatch):
    """One volume of a 4D image is selected; a 3D image is passed through."""
    monkeypatch.chdir(tmp_path)
    data = np.arange(2 * 3 * 4 * 5, dtype='int16').reshape((2, 3, 4, 5))
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    nb.Nifti1Image(data, affine).to_filename(tmp_path / 'series.nii.gz')
    nb.Nifti1Image(data[..., 0], affine).to_filename(tmp_path / 'volume.nii.gz')

    selected = nb.load(_select_volume(str(tmp_path / 'series.nii.gz'), 2))
    assert selected.shape == (2, 3, 4)
    assert selected.get_data_dtype() == np.float32
    assert np.allclose(selected.affine, affine)
    assert np.allclose(selected.get_fdata(), data[..., 2])

    # An index past the end selects the last volume
    last = nb.load(_select_volume(str(tmp_path / 'series.nii.gz'), 9))
    assert np.allclose(last.get_fdata(), data[..., -1])

    volume = str(tmp_path / 'volume.nii.gz')
    assert _select_volume(volume, 2) == volume


def test_early_mean_series(tmp_path: Path, monkeypatch):
    """Early volumes close to the first one after the dummy scans are averaged."""
    import nitransforms as nt

    monkeypatch.chdir(tmp_path)
    n_vols = 8
    data = np.arange(2 * 3 * 4 * n_vols, dtype='int16').reshape((2, 3, 4, n_vols))
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    nb.Nifti1Image(data, affine).to_filename(tmp_path / 'series.nii.gz')
    nb.Nifti1Image(data[..., 0], affine).to_filename(tmp_path / 'volume.nii.gz')

    # Head positions: volumes 3 and 5 move 1 mm, volume 6 rotates 2 degrees
    matrices = np.tile(np.eye(4), (n_vols, 1, 1))
    matrices[:, 0, 3] = 0.1
    matrices[3, 0, 3] = 1.1
    matrices[5, 1, 3] = 1.0
    angle = np.deg2rad(2.0)
    matrices[6, :2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    xfm_file = tmp_path / 'hmc.txt'
    nt.linear.LinearTransformsMapping(matrices).to_filename(xfm_file, fmt='itk')

    def early_mean(**kwargs):
        return nb.load(
            _early_mean_series(str(tmp_path / 'series.nii.gz'), str(xfm_file), **kwargs)
        )

    # Volume 0 is a dummy scan; volume 1 is the base
    mean = early_mean(skip_vols=1, n_vols=30)
    assert mean.shape == (2, 3, 4)
    assert mean.get_data_dtype() == np.float32
    assert np.allclose(mean.affine, affine)
    assert np.allclose(mean.get_fdata(), data[..., [1, 2, 4, 7]].mean(axis=-1))

    # The window is limited to n_vols volumes
    window = early_mean(skip_vols=1, n_vols=3)
    assert np.allclose(window.get_fdata(), data[..., [1, 2]].mean(axis=-1))

    # A looser threshold keeps the translated volumes, but not the rotated one
    loose = early_mean(skip_vols=1, max_rmsd=1.2)
    assert np.allclose(loose.get_fdata(), data[..., [1, 2, 3, 4, 5, 7]].mean(axis=-1))

    # If skip_vols leaves no volumes, the window starts at the first volume
    assert np.allclose(
        early_mean(skip_vols=n_vols).get_fdata(), data[..., [0, 1, 2, 4, 7]].mean(axis=-1)
    )

    volume = str(tmp_path / 'volume.nii.gz')
    assert _early_mean_series(volume, str(xfm_file)) == volume

    # The transforms must match the volumes
    nt.linear.LinearTransformsMapping(matrices[:-1]).to_filename(tmp_path / 'short.txt', fmt='itk')
    with pytest.raises(ValueError, match='head-motion transforms'):
        _early_mean_series(str(tmp_path / 'series.nii.gz'), str(tmp_path / 'short.txt'))


def test_mean_series(tmp_path: Path, monkeypatch):
    """A 4D image is averaged over time; a 3D image is passed through."""
    monkeypatch.chdir(tmp_path)
    data = np.arange(2 * 3 * 4 * 5, dtype='int16').reshape((2, 3, 4, 5))
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    nb.Nifti1Image(data, affine).to_filename(tmp_path / 'series.nii.gz')
    nb.Nifti1Image(data[..., 0], affine).to_filename(tmp_path / 'volume.nii.gz')

    mean = nb.load(_mean_series(str(tmp_path / 'series.nii.gz')))
    assert mean.shape == (2, 3, 4)
    assert mean.get_data_dtype() == np.float32
    assert np.allclose(mean.affine, affine)
    assert np.allclose(mean.get_fdata(), data.mean(axis=-1))

    volume = nb.load(_mean_series(str(tmp_path / 'volume.nii.gz')))
    assert np.allclose(volume.get_fdata(), data[..., 0])


def test_mean_series_skip_vols(tmp_path: Path, monkeypatch):
    """The first volumes are left out of the average, unless that leaves none."""
    monkeypatch.chdir(tmp_path)
    data = np.arange(2 * 3 * 4 * 5, dtype='int16').reshape((2, 3, 4, 5))
    nb.Nifti1Image(data, np.eye(4)).to_filename(tmp_path / 'series.nii.gz')

    mean = nb.load(_mean_series(str(tmp_path / 'series.nii.gz'), 2))
    assert np.allclose(mean.get_fdata(), data[..., 2:].mean(axis=-1))

    mean = nb.load(_mean_series(str(tmp_path / 'series.nii.gz'), 5))
    assert np.allclose(mean.get_fdata(), data.mean(axis=-1))
