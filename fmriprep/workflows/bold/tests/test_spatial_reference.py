"""Spatial reference provenance in actual derivative sidecars."""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nipype.pipeline.engine.utils import evaluate_connect_function

from fmriprep import config
from fmriprep.interfaces.bids import _spatial_reference_uri, _surface_reference_metadata
from fmriprep.workflows.bold.outputs import (
    init_ds_bold_native_wf,
    init_ds_boldmask_wf,
    init_ds_boldref_wf,
    init_ds_volumes_wf,
)
from fmriprep.workflows.bold.resampling import init_bold_surf_wf, init_wb_surf_surf_wf


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    out = tmp_path / 'out'
    tf = tmp_path / 'templateflow'
    source = raw / 'sub-01' / 'func' / 'sub-01_task-rest_bold.nii.gz'
    run_ref = out / 'sub-01' / 'func' / 'sub-01_task-rest_space-run_boldref.nii.gz'
    anat_ref = out / 'sub-01' / 'anat' / 'sub-01_desc-preproc_T1w.nii.gz'
    std_ref = tf / 'tpl-MNI152NLin2009cAsym' / 'tpl-MNI152NLin2009cAsym_res-02_T1w.nii.gz'
    data = np.arange(8, dtype='float32').reshape((2, 2, 2))
    for path in (source, run_ref, anat_ref, std_ref):
        path.parent.mkdir(parents=True, exist_ok=True)
        nb.Nifti1Image(data, np.eye(4)).to_filename(path)
    monkeypatch.setattr(config.execution, 'dataset_links', {'raw': raw, 'templateflow': tf})
    return raw, out, source, run_ref, anat_ref, std_ref, data


def _reference_for(workflow, sink, ref, *, node_name='spatial_reference'):
    """Execute the actual provenance edge feeding the writer."""
    node = workflow.get_node(node_name)
    node.inputs.in1 = str(ref)
    result = node.interface.run().outputs.out
    edge = workflow._graph.get_edge_data(node, sink)['connect']
    (function, _) = next((source, dest) for source, dest in edge if dest == 'SpatialReference')
    return evaluate_connect_function(function[1], function[2], result)


@pytest.mark.parametrize('mode', ['native', 'native_t2star', 'T1w', 'standard'])
def test_volume_spatial_reference(fixture, mode, tmp_path):
    raw, out, source, run_ref, anat_ref, std_ref, data = fixture
    metadata = {'RepetitionTime': 2.0}
    if mode.startswith('native'):
        workflow = init_ds_bold_native_wf(
            source_file=str(source),
            bids_root=raw,
            output_dir=out,
            multiecho=mode == 'native_t2star',
            bold_output=True,
            echo_output=False,
            all_metadata=[metadata],
        )
        sinks = ['ds_t2star_bold'] if mode == 'native_t2star' else ['ds_bold']
        reference = run_ref
        expected = 'bids::' + str(run_ref.relative_to(out))
    else:
        workflow = init_ds_volumes_wf(
            source_file=str(source),
            bids_root=raw,
            output_dir=out,
            multiecho=True,
            metadata=metadata,
        )
        sinks = ['ds_bold', 'ds_ref', 'ds_mask', 'ds_t2star_std']
        reference = anat_ref if mode == 'T1w' else std_ref
        expected = (
            'bids::' + str(anat_ref.relative_to(out))
            if mode == 'T1w'
            else 'bids:templateflow:tpl-MNI152NLin2009cAsym/'
            'tpl-MNI152NLin2009cAsym_res-02_T1w.nii.gz'
        )

    for name in sinks:
        node = workflow.get_node(name)
        sink = node.interface
        sink.inputs.in_file = str(source)
        if not mode.startswith('native'):
            sink.inputs.space = 'T1w' if mode == 'T1w' else 'MNI152NLin2009cAsym'
        sink.inputs.SpatialReference = _reference_for(workflow, node, reference)
        sink.inputs.Sources = ['bids:raw:' + str(source.relative_to(raw))]
        result = sink.run(cwd=str(tmp_path)).outputs
        sidecar = json.loads(Path(result.out_meta).read_text())
        assert sidecar['SpatialReference'] == expected
        assert sidecar['Sources'] == sink.inputs.Sources
        if name == 'ds_bold':
            assert sidecar['RepetitionTime'] == 2.0
            np.testing.assert_array_equal(nb.load(result.out_file).get_fdata(), data)


def test_multiecho_reference_and_timing(fixture, tmp_path):
    """Execute the full native writer workflow with two separate echoes."""
    raw, out, source, run_ref, _, _, data = fixture
    echoes = []
    for echo in (1, 2):
        path = source.with_name(source.name.replace('_bold', f'_echo-{echo}_bold'))
        nb.Nifti1Image(data, np.eye(4)).to_filename(path)
        echoes.append(str(path))
    workflow = init_ds_bold_native_wf(
        source_file=echoes,
        bids_root=raw,
        output_dir=out,
        multiecho=True,
        bold_output=False,
        echo_output=True,
        all_metadata=[
            {'RepetitionTime': 2.0, 'EchoTime': 0.01},
            {'RepetitionTime': 2.0, 'EchoTime': 0.03},
        ],
    )
    workflow.base_dir = tmp_path / 'echo_work'
    workflow.inputs.inputnode.run_boldref = str(run_ref)
    workflow.inputs.inputnode.bold_echos = echoes
    workflow.inputs.inputnode.source_files = echoes
    workflow.run()
    sidecars = sorted(out.rglob('*echo-*_desc-preproc_bold.json'))
    assert len(sidecars) == 2
    for path, te in zip(sidecars, (0.01, 0.03), strict=True):
        metadata = json.loads(path.read_text())
        assert metadata['SpatialReference'] == 'bids::' + str(run_ref.relative_to(out))
        assert metadata['EchoTime'] == te
        assert metadata['RepetitionTime'] == 2.0


def test_reference_and_mask(fixture, tmp_path):
    raw, out, source, run_ref, _, _, _ = fixture
    reference = init_ds_boldref_wf(
        source_file=str(source), bids_root=raw, output_dir=out, desc='hmc', space='orig'
    )
    reference.base_dir = tmp_path / 'ref_work'
    reference.inputs.inputnode.source_files = [str(source)]
    reference.inputs.inputnode.boldref = str(source)
    reference.run()
    sidecar = next(out.rglob('*desc-hmc_boldref.json'))
    assert json.loads(sidecar.read_text())['SpatialReference'] == 'orig'

    mask = init_ds_boldmask_wf(source_file=str(source), output_dir=out, desc='brain', space='run')
    mask.base_dir = tmp_path / 'mask_work'
    mask.inputs.inputnode.source_files = [str(run_ref)]
    mask.inputs.inputnode.boldmask = str(source)
    mask.run()
    sidecar = next(out.rglob('*desc-brain_mask.json'))
    assert json.loads(sidecar.read_text())['SpatialReference'] == (
        'bids::' + str(run_ref.relative_to(out))
    )


def test_freesurfer_surface_references(fixture, tmp_path):
    _, out, source, _, _, _, _ = fixture
    workflow = init_bold_surf_wf(
        mem_gb=1,
        surface_spaces=['fsaverage5'],
        medial_surface_nan=False,
        metadata={'RepetitionTime': 2.0},
        output_dir=out,
    )
    meshes = workflow.get_node('target_meshes')
    meshes.inputs.subjects_dir = str(tmp_path / 'external-freesurfer')
    meshes.inputs.target = 'fsaverage5'
    references = meshes.interface.run(cwd=str(tmp_path)).outputs.out
    assert [Path(path).name for path in references] == ['lh.white', 'rh.white']
    uri_node = workflow.get_node('mesh_reference')
    uri_node.inputs.in1 = references
    uris = uri_node.interface.run(cwd=str(tmp_path)).outputs.out
    node = workflow.get_node('ds_bold_surfs')
    edge = workflow._graph.get_edge_data(uri_node, node)['connect']
    (function, _) = next((src, dest) for src, dest in edge if dest == 'meta_dict')
    node.inputs.meta_dict = evaluate_connect_function(function[1], function[2], uris)
    files = []
    for hemi in ('L', 'R'):
        path = tmp_path / f'{hemi}.func.gii'
        image = nb.gifti.GiftiImage(darrays=[nb.gifti.GiftiDataArray(np.ones(3, dtype='float32'))])
        image.to_filename(path)
        files.append(str(path))
    node.inputs.in_file = files
    node.inputs.source_file = str(source)
    node.inputs.space = 'fsaverage5'
    node.base_dir = str(tmp_path / 'surface_work')
    result = node.run().outputs
    for path, reference in zip(result.out_meta, references, strict=True):
        metadata = json.loads(Path(path).read_text())
        assert metadata['SpatialReference'] == Path(reference).as_uri()
        assert metadata['RepetitionTime'] == 2.0


def test_workbench_reference_order(monkeypatch, tmp_path):
    import templateflow.api as tf

    def get(**kwargs):
        return tmp_path / f'tpl-fsLR_hemi-{kwargs["hemi"]}_den-32k_sphere.surf.gii'

    monkeypatch.setattr(tf, 'get', get)
    monkeypatch.setattr(tf, 'get_metadata', lambda _: {'Name': 'fsLR'})
    workflow = init_wb_surf_surf_wf(template='fsLR', density='32k', omp_nthreads=1, mem_gb=1)
    select = workflow.get_node('select_surfaces')
    assert [Path(path).name for path in select.inputs.template_sphere] == [
        'tpl-fsLR_hemi-L_den-32k_sphere.surf.gii',
        'tpl-fsLR_hemi-R_den-32k_sphere.surf.gii',
    ]
    edge = workflow._graph.get_edge_data(select, workflow.get_node('outputnode'))
    assert ('template_sphere', 'template_sphere') in edge['connect']


def test_reference_uri_contract(tmp_path):
    assert _spatial_reference_uri(['bids::sub-01/anat/sub-01_T1w.nii.gz']).startswith('bids::')
    assert _spatial_reference_uri([str(tmp_path / 'external file.nii.gz')]).startswith('file://')
    assert _surface_reference_metadata(['bids::L', 'bids::R']) == [
        {'SpatialReference': 'bids::L'},
        {'SpatialReference': 'bids::R'},
    ]
    with pytest.raises(ValueError, match='exactly one'):
        _spatial_reference_uri([])
    with pytest.raises(ValueError, match='left and right'):
        _surface_reference_metadata(['bids::L'])
