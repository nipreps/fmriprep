"""Tests for the BOLD confounds workflows."""

import shutil
from pathlib import Path

import nibabel as nb
import nitransforms as nt
import numpy as np
import pandas as pd
import pytest
from nibabel.volumeutils import shape_zoom_affine
from nipype.interfaces.base import DynamicTraitedSpec, SimpleInterface
from nipype.interfaces.io import IOBase, add_traits
from nipype.pipeline import engine as pe
from pandas.testing import assert_frame_equal

from ....interfaces.confounds import MergeConfounds
from ..confounds import (
    init_bold_compcor_wf,
    init_bold_confound_masks_wf,
    init_bold_confs_wf,
)

pytestmark = pytest.mark.skipif(
    shutil.which('antsApplyTransforms') is None, reason='ANTs is required'
)

COMPCOR = ('t_comp_cor_', 'a_comp_cor_', 'c_comp_cor_', 'w_comp_cor_', 'edge_comp_')


class PassThrough(SimpleInterface, IOBase):
    """Test class that works like an IdentityInterface but is not pruned from the graph."""

    input_spec = DynamicTraitedSpec
    output_spec = DynamicTraitedSpec

    def __init__(self, names, **inputs):
        super().__init__()
        self._names = names
        add_traits(self.inputs, names)
        self.inputs.trait_set(**inputs)

    def _add_output_traits(self, base):
        return add_traits(base, self._names)

    def _run_interface(self, runtime):
        self._results = {n: getattr(self.inputs, n) for n in self._names}
        return runtime


def synthetic_run(path, n_vols=100, tr=2.0, shape=(36, 36, 36), zoom=3.0):
    """Write a synthetic run in which every confound family is non-empty."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    affine = shape_zoom_affine(shape, [zoom] * 3, False)
    ijk = np.indices(shape).reshape(3, -1).T
    r = np.linalg.norm(nb.affines.apply_affine(affine, ijk), axis=1).reshape(shape)

    # 48mm mask, with concentric tissue layers: WM < 20mm, CSF > 28mm, GM in between
    brain = r < 48
    wm = np.clip((20 - r) / 3, 0, 1)
    csf = np.clip((r - 28) / 3, 0, 1) * brain
    gm = brain * np.clip(1 - wm - csf, 0, 1)

    out = {}
    for name, data in {'gm': gm, 'wm': wm, 'csf': csf}.items():
        nb.Nifti1Image(data.astype('f4'), affine).to_filename(path / f'{name}.nii.gz')
    out['t1w_tpms'] = [str(path / f'{n}.nii.gz') for n in ('gm', 'wm', 'csf')]

    mask = nb.Nifti1Image(brain.astype('u1'), affine)
    mask.to_filename(path / 'mask.nii.gz')
    out['t1w_mask'] = out['run_mask'] = str(path / 'mask.nii.gz')

    base = 100 * brain + 50 * csf
    bold = base[..., None] + rng.normal(0, 1, (*shape, n_vols)) * (brain[..., None] * 5 + 1)
    bold += np.linspace(0, 5, n_vols) * brain[..., None]
    img = nb.Nifti1Image(bold.astype('f4'), affine)
    img.header.set_xyzt_units('mm', 'sec')
    img.header['pixdim'][4] = tr
    bold_file = path / 'sub-01' / 'func' / 'sub-01_task-rest_bold.nii.gz'
    bold_file.parent.mkdir(parents=True, exist_ok=True)
    img.to_filename(bold_file)
    out['bold'] = str(bold_file)

    nb.Nifti1Image(base.astype('f4'), affine).to_filename(path / 'boldref.nii.gz')
    out['hmc_boldref'] = str(path / 'boldref.nii.gz')

    mats = np.tile(np.eye(4), (n_vols, 1, 1))
    mats[:, :3, 3] = rng.normal(0, 0.02, (n_vols, 3))
    nt.linear.LinearTransformsMapping(mats, reference=out['hmc_boldref']).to_filename(
        path / 'hmc.txt', fmt='itk'
    )
    out['motion_xfm'] = str(path / 'hmc.txt')
    nt.linear.Affine(np.eye(4)).to_filename(path / 'run2anat.txt', fmt='itk')
    out['run2anat_xfm'] = str(path / 'run2anat.txt')
    out['skip_vols'] = 3
    return out


def _connect_available(node, inputs):
    """Apply the available inputs to the node's inputnode, if they exist."""
    for key, value in inputs.items():
        if key in node.inputs.inputnode.copyable_trait_names():
            setattr(node.inputs.inputnode, key, value)


def _run(inputs, work_dir, out_dir, *, confs=True, compcor=False):
    """Chain the masks workflow into the chosen workflows and merge their confounds."""
    masks = init_bold_confound_masks_wf(mem_gb=1)
    workflows = []
    md = {'RepetitionTime': 2.0}
    if confs:
        workflows.append(
            init_bold_confs_wf(
                mem_gb=1, metadata=md, regressors_dvars_th=1.5, regressors_fd_th=0.5
            )
        )
    if compcor:
        workflows.append(init_bold_compcor_wf(mem_gb=1, metadata=md, regressors_all_comps=False))
    merge = pe.Node(MergeConfounds(2), name='merge_confounds')
    wf = pe.Workflow(name='chain', base_dir=work_dir)
    for node in (masks, *workflows):
        _connect_available(node, inputs)
    mask_fields = ['csf_mask', 'wm_mask', 'csf_wm_mask', 'crown_mask']
    for i, current in enumerate(workflows, start=1):
        fields = [f for f in mask_fields if f in current.inputs.inputnode.copyable_trait_names()]
        wf.connect([
            (masks, current, [(f'outputnode.{f}', f'inputnode.{f}') for f in fields]),
            (current, merge, [
                ('outputnode.confounds_file', f'in{i}'),
                ('outputnode.confounds_metadata', f'metadata{i}'),
            ]),
        ])  # fmt:skip
    for name in wf.list_node_names():
        if name.split('.')[-1].startswith('ds_report'):
            node = wf.get_node(name)
            node.inputs.base_directory = str(out_dir)
            node.inputs.source_file = inputs['bold']

    res = wf.run()
    outputs = {n.name: n for n in res.nodes()}['merge_confounds'].result.outputs
    return pd.read_table(outputs.out_file), outputs.out_metadata


@pytest.fixture(scope='session')
def run_inputs(tmp_path_factory):
    return synthetic_run(tmp_path_factory.mktemp('inputs'))


@pytest.fixture(scope='session')
def work_dir(tmp_path_factory):
    # Use a common work directory to take advantage of caching
    # Should be one directory per xdist worker, so speedup is still possible
    return tmp_path_factory.mktemp('work')


@pytest.fixture(autouse=True)
def caplog_setup(caplog):
    with caplog.at_level('ERROR', logger='nipype.workflow'):
        yield


def test_bold_confs_wf_columns(tmp_path, run_inputs, work_dir):
    df, meta = _run(run_inputs, work_dir, tmp_path)

    assert len(df) == 100
    assert not any(c for c in df.columns if c.startswith(COMPCOR) or c == 'tcompcor')
    expected = {
        'global_signal',
        'csf',
        'white_matter',
        'csf_wm',
        'dvars',
        'std_dvars',
        'framewise_displacement',
        'rmsd',
        *(f'trans_{axis}' for axis in 'xyz'),
        *(f'rot_{axis}' for axis in 'xyz'),
        'cosine00',
        *(f'non_steady_state_outlier{n:02d}' for n in range(3)),
        'global_signal_derivative1_power2',
    }
    assert expected <= set(df.columns)
    assert not {'tCompCor', 'aCompCor', 'EdgeRegressor'} & {v.get('Method') for v in meta.values()}
    assert meta['csf'] == {'Method': 'Mean'}


def test_bold_compcor_wf_columns(tmp_path, run_inputs, work_dir):
    cheap, cheap_meta = _run(run_inputs, work_dir, tmp_path / 'cheap')
    compcor, compcor_meta = _run(
        run_inputs, work_dir, tmp_path / 'compcor', confs=False, compcor=True
    )
    merged, merged_meta = _run(run_inputs, work_dir, tmp_path / 'merged', compcor=True)

    assert all(c.startswith(COMPCOR) or c == 'tcompcor' for c in compcor.columns)
    assert 'tcompcor' in compcor.columns
    for prefix in COMPCOR:
        assert f'{prefix}00' in compcor.columns
    # The metadata also holds dropped_* entries, which have no column
    assert set(compcor.columns) <= set(compcor_meta)
    assert {'tCompCor', 'aCompCor', 'EdgeRegressor'} <= {
        v.get('Method') for v in compcor_meta.values()
    }

    assert_frame_equal(merged[cheap.columns], cheap)
    assert_frame_equal(merged[compcor.columns], compcor)
    assert all(merged_meta[key] == value for key, value in cheap_meta.items())
    assert all(merged_meta[key] == value for key, value in compcor_meta.items())


def test_bold_confound_masks_wf(run_inputs, work_dir):
    rois = ['csf', 'wm', 'csf_wm', 'crown']
    masks = init_bold_confound_masks_wf(mem_gb=1)
    _connect_available(masks, run_inputs)
    wf = pe.Workflow(name='chain', base_dir=work_dir)
    wf.connect([
        (masks, pe.Node(PassThrough(rois), name='sink'), [
            (f'outputnode.{roi}_mask', roi) for roi in rois
        ]),
    ])  # fmt:skip
    res = wf.run()
    outputs = {n.name: n for n in res.nodes()}['sink'].result.outputs

    run_mask = np.asanyarray(nb.load(run_inputs['run_mask']).dataobj) > 0
    masks_data = {}
    for field in rois:
        img = nb.load(getattr(outputs, field))
        data = np.asanyarray(img.dataobj)
        assert img.shape == run_mask.shape
        # Tissue masks keep their values above the 0.99 threshold
        assert ((data == 0) | ((data >= 0.99) & (data <= 1))).all()
        assert data.any()
        masks_data[field] = data > 0

    # On the synthetic run, CSF lies at r > 28 mm and WM at r < 20 mm
    affine = nb.load(run_inputs['run_mask']).affine
    ijk = np.indices(run_mask.shape).reshape(3, -1).T
    r = np.linalg.norm(nb.affines.apply_affine(affine, ijk), axis=1).reshape(run_mask.shape)
    csf, wm, csf_wm = masks_data['csf'], masks_data['wm'], masks_data['csf_wm']
    assert csf[r > 28].any()
    assert not csf[r < 28].any()
    assert wm[r < 20].any()
    assert not wm[r > 20].any()
    assert not masks_data['crown'][r < 20].any()
    # Combined mask is a subset of the union
    assert not (csf_wm & ~(csf | wm)).any()
