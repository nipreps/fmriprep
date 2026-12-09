import logging
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nipype.pipeline.engine.utils import generate_expanded_graph
from niworkflows.utils.testing import generate_bids_skeleton

from .... import config
from ....interfaces.resampling import ReduceSeries
from ....utils.bids import collect_func_derivatives, dismiss_echo, extract_entities
from ....utils.testing import write_derivatives
from ...tests import mock_config
from ...tests.layouts import get_layout
from ..apply import init_bold_volumetric_resample_wf
from ..fit import get_sbrefs, init_bold_fit_wf, init_bold_native_wf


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
    # With MEDIC, the SBRef is registered to the HMC boldref,
    # unless the coregistration reference is precomputed
    register_sbref = 'run_boldref' not in include
    if fieldmap_id == 'medic':
        registers = register_sbref
    else:
        registers = fieldmap_id is not None and 'run2fmap' not in include
    assert (wf.get_node('fmapreg_wf') is not None) == registers

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)

    def edge(src, dst):
        return wf._graph.get_edge_data(wf.get_node(src), wf.get_node(dst))['connect']

    node_names = wf.list_node_names()
    # Only a dynamic fieldmap is used as is on the grid of the BOLD series, and checked
    assert ('check_fmap' in node_names) is (fieldmap_id == 'medic')
    if fieldmap_id == 'medic':
        # A dynamic fieldmap is averaged in boldref space, not reconstructed
        assert 'boldref_fmap' in node_names
        # The SBRef-to-HMC registration is not saved
        assert not any(name.startswith('ds_fmapreg_wf.') for name in node_names)
        # The field is checked against the grid of the BOLD series before it is averaged
        assert ('fmap', 'fieldmap') in edge('inputnode', 'check_fmap')
        assert ('bold_file', 'bold_file') in edge('hmcref_buffer', 'check_fmap')
        assert ('out_file', 'in_file') in edge('check_fmap', 'boldref_fmap')
        assert not wf._graph.has_edge(wf.get_node('inputnode'), wf.get_node('boldref_fmap'))
    elif registers:
        # A static fieldmap is registered to its own reference, and the transform is saved
        assert ('fmap_ref', 'inputnode.fmap_ref') in edge('inputnode', 'fmapreg_wf')
        assert ('fmap_mask', 'inputnode.fmap_mask') in edge('inputnode', 'fmapreg_wf')
        assert any(name.startswith('ds_fmapreg_wf.') for name in node_names)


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
@pytest.mark.parametrize('jacobian', [True, False])
def test_bold_native(
    bids_root: Path,
    tmp_path: Path,
    task: str,
    fieldmap_id: str | None,
    run_stc: bool,
    jacobian: bool,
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
            jacobian=jacobian,
            omp_nthreads=1,
        )

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)

    if fieldmap_id == 'medic':
        # A dynamic fieldmap is passed to the resampler as is, not reconstructed
        assert 'boldref_fmap' not in wf.list_node_names()
        inputnode, boldref_bold = wf.get_node('inputnode'), wf.get_node('boldref_bold')
        assert ('fmap', 'fieldmap') in wf._graph.get_edge_data(inputnode, boldref_bold)['connect']
        assert boldref_bold.inputs.fieldmap_space == 'source'
        assert 'fmap_grad' not in wf.list_node_names()
        assert (boldref_bold.inputs.fieldmap_gradient == 'estimate') is jacobian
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
        assert resample.inputs.fieldmap_space == 'source'
        assert (resample.inputs.fieldmap_gradient == 'estimate') is jacobian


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

    boldref_fmap = wf.get_node('boldref_fmap')
    assert isinstance(boldref_fmap.interface, ReduceSeries)
    method = {'first-field': 'first', 'early-field': 'early'}.get(medic_boldref, 'mean')
    assert boldref_fmap.inputs.method == method

    corrected = medic_boldref == 'corrected-bold'
    node_names = wf.list_node_names()
    assert ('corrected_bold' in node_names) is corrected
    # The gradient is estimated by the resampler, never reconstructed
    assert 'boldref_grad' not in node_names
    assert ('unwarp_boldref' in node_names) is not corrected
    # The SBRef is not used for a reference built from the corrected BOLD series
    uses_sbref = sbref and not corrected
    assert any(name.startswith('raw_sbref_wf.') for name in node_names) is uses_sbref
    # An SBRef is registered to the HMC boldref before it is unwarped
    assert any(name.startswith('fmapreg_wf.') for name in node_names) is uses_sbref
    # The SBRef-to-HMC registration is not saved
    assert not any(name.startswith('ds_fmapreg_wf.') for name in node_names)

    # The fieldmap is in the space of the HMC boldref
    assert 'boldref_fmap_series' not in node_names
    # Every consumer gets the field once it is checked against the grid of the BOLD series
    assert ('fmap', 'fieldmap') in edge('inputnode', 'check_fmap')
    assert ('bold_file', 'bold_file') in edge('hmcref_buffer', 'check_fmap')
    assert ('out_file', 'in_file') in edge('check_fmap', 'boldref_fmap')
    assert not wf._graph.has_edge(wf.get_node('inputnode'), boldref_fmap)
    assert ('boldref', 'ref_file') in edge('hmcref_buffer', 'boldref_fmap')
    assert ('hmc_xforms', 'transforms') in edge('hmc_buffer', 'boldref_fmap')

    if corrected:
        assert ('out_file', 'fieldmap') in edge('check_fmap', 'corrected_bold')
        assert not wf._graph.has_edge(wf.get_node('inputnode'), wf.get_node('corrected_bold'))
        assert ('hmc_xforms', 'transforms') in edge('hmc_buffer', 'corrected_bold')
        corrected_boldref = wf.get_node('corrected_boldref')
        assert isinstance(corrected_boldref.interface, ReduceSeries)
        assert corrected_boldref.inputs.method == 'mean'
        assert ('dummy_scans', 'skip_vols') in edge('hmcref_buffer', 'corrected_boldref')
        # The corrected frames are already in boldref space
        assert not wf._graph.has_edge(wf.get_node('hmc_buffer'), corrected_boldref)
        assert 'ref_file' not in [c[1] for c in edge('corrected_bold', 'corrected_boldref')]
        resample = wf.get_node('corrected_bold')
        assert resample.inputs.fieldmap_space == 'source'
    else:
        assert ('boldref', 'ref_file') in edge('hmcref_buffer', 'unwarp_boldref')
        resample = wf.get_node('unwarp_boldref')
        # The field is on the grid of the reference being unwarped
        assert resample.inputs.fieldmap_space == 'source'
    assert (resample.inputs.fieldmap_gradient == 'estimate') is jacobian

    # The field and head-motion transforms are provenance of the reference in every mode
    assert edge('inputnode', 'coreg_ref_source_files').count(('fmap', 'in2')) == 1
    assert edge('hmc_buffer', 'coreg_ref_source_files').count(('hmc_xforms', 'in3')) == 1

    if uses_sbref:
        # The SBRef is registered to the HMC boldref, masked by its own skull-stripping
        assert ('boldref', 'inputnode.fmap_ref') in edge('hmcref_buffer', 'fmapreg_wf')
        assert ('outputnode.mask_file', 'inputnode.fmap_mask') in edge(
            'hmcref_skullstrip_wf', 'fmapreg_wf'
        )
        assert {
            ('outputnode.bias_corrected_file', 'inputnode.target_ref'),
            ('outputnode.mask_file', 'inputnode.target_mask'),
        } <= set(edge('enhance_and_skullstrip_bold_wf', 'fmapreg_wf'))
        assert ('outputnode.target2fmap_xfm', 'in_xfms') in edge('fmapreg_wf', 'itk_mat2txt')
        for consumer in ('unwarp_boldref', 'sbref_fmap', 'sbref_hmc'):
            assert ('out_xfm', 'transforms') in edge('itk_mat2txt', consumer)
        assert 'single-band reference' in wf.get_node('fmapreg_wf').__desc__
        assert ('out_file', 'sdc_boldref') in edge('sbref_hmc', 'outputnode')
        # The field is moved from HMC boldref space onto the grid of the SBRef
        assert ('out_file', 'in_file') in edge('boldref_fmap', 'sbref_fmap')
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
    # Dummy scans are skipped by the single-frame and early references only
    skips = ('dummy_scans', 'skip_vols') in edge('hmcref_buffer', 'boldref_fmap')
    assert skips is (medic_boldref in ('first-field', 'early-field'))


def test_bold_fit_medic_precomputed_run_boldref(bids_root: Path, tmp_path: Path, monkeypatch):
    """A precomputed coregistration reference skips the SBRef registration for MEDIC."""
    func = bids_root / 'sub-01' / 'func'
    bold_series = [str(func / 'sub-01_task-rest_run-1_bold.nii.gz')]
    img = nb.Nifti1Image(np.zeros((10, 10, 10, 10)), np.eye(4))
    img.to_filename(bold_series[0])
    img.slicer[..., 0].to_filename(func / 'sub-01_task-rest_run-1_sbref.nii.gz')
    run_boldref = tmp_path / 'sub-01_task-rest_run-1_desc-coreg_boldref.nii.gz'
    img.slicer[..., 0].to_filename(run_boldref)

    with mock_config(bids_dir=bids_root):
        monkeypatch.setattr(config.workflow, 'bold2anat_init', 't1w')
        wf = init_bold_fit_wf(
            bold_series=bold_series,
            precomputed={'boldrefs': {'run': str(run_boldref)}},
            fieldmap_id='medic',
            dynamic_fieldmap=True,
            omp_nthreads=1,
        )

    flatgraph = wf._create_flat_graph()
    generate_expanded_graph(flatgraph)

    node_names = wf.list_node_names()
    assert not any(name.startswith(('fmapreg_wf.', 'ds_fmapreg_wf.')) for name in node_names)
    assert 'sbref_hmc' not in node_names
    # The reports still get a reference for the field: the HMC boldref it lives on
    hmcref_buffer, outputnode = wf.get_node('hmcref_buffer'), wf.get_node('outputnode')
    connect = wf._graph.get_edge_data(hmcref_buffer, outputnode)['connect']
    assert ('boldref', 'sdc_boldref') in connect
