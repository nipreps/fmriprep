import json

import nibabel as nb
import numpy as np
import pytest

from fmriprep import config
from fmriprep.workflows.bold.outputs import init_ds_bold_native_wf


@pytest.mark.parametrize(
    ('n_echoes', 'bold_output', 'with_fieldmap'),
    [(1, True, True), (1, True, False), (3, True, True), (3, False, False)],
)
def test_native_bold_sources(tmp_path, monkeypatch, n_echoes, bold_output, with_fieldmap):
    raw_dir = tmp_path / 'raw'
    output_dir = tmp_path / 'derivatives'
    func = 'sub-01/func/sub-01_task-rest'
    echoes = [f'_echo-{i}' for i in range(1, n_echoes + 1)] if n_echoes > 1 else ['']
    raw_paths = [f'{func}{echo}_bold.nii.gz' for echo in echoes]
    (raw_dir / func).parent.mkdir(parents=True)
    (output_dir / func).parent.mkdir(parents=True)
    source_files = [str(raw_dir / path) for path in raw_paths]
    img = nb.Nifti1Image(np.zeros((2, 2, 2, 3), dtype='float32'), np.eye(4))
    for path in source_files:
        img.to_filename(path)

    monkeypatch.setattr(config.execution, 'dataset_links', {'raw': str(raw_dir)})
    metadata = [{'RepetitionTime': 2.0, 'EchoTime': 0.01 * i} for i in range(1, n_echoes + 1)]
    wf = init_ds_bold_native_wf(
        source_file=source_files,
        bids_root=str(raw_dir),
        output_dir=output_dir,
        multiecho=n_echoes > 1,
        bold_output=bold_output,
        echo_output=n_echoes > 1,
        all_metadata=metadata,
    )
    wf.base_dir = str(tmp_path / 'work')
    inputs = wf.inputs.inputnode
    inputs.source_files = source_files
    inputs.bold = source_files[0]
    inputs.bold_echos = source_files
    motion = f'{func}_from-orig_to-run_mode-image_desc-hmc_xfm.txt'
    run_ref = f'{func}_space-run_boldref.nii.gz'
    inputs.motion_xfm = str(output_dir / motion)
    inputs.run_boldref = str(output_dir / run_ref)
    shared_paths = [motion]
    if with_fieldmap:
        transform = f'{func}_from-run_to-auto00000_mode-image_desc-fmap_xfm.txt'
        coeffs = [
            f'sub-01/fmap/sub-01_fmapid-auto00000_desc-coeff{i}_fieldmap.nii.gz' for i in range(2)
        ]
        inputs.run2fmap_xfm = str(output_dir / transform)
        inputs.fmap_coeff = [str(output_dir / path) for path in coeffs]
        shared_paths.extend([transform, *coeffs])
    if bold_output and n_echoes > 1:
        t2star = tmp_path / 't2star.nii.gz'
        nb.Nifti1Image(np.ones((2, 2, 2), dtype='float32'), np.eye(4)).to_filename(t2star)
        inputs.t2star = str(t2star)

    wf.run()

    raw_uris = [f'bids:raw:{path}' for path in raw_paths]
    shared_uris = [f'bids::{path}' for path in [*shared_paths, run_ref]]
    combined = output_dir / f'{func}_desc-preproc_bold.json'
    if bold_output:
        sidecar = json.loads(combined.read_text())
        assert sidecar['Sources'] == [*raw_uris, *shared_uris]
    else:
        assert not combined.exists()
    if n_echoes > 1:
        for echo, raw_uri, echo_metadata in zip(echoes, raw_uris, metadata, strict=True):
            path = output_dir / f'{func}{echo}_desc-preproc_bold.json'
            sidecar = json.loads(path.read_text())
            assert sidecar['Sources'] == [raw_uri, *shared_uris]
            assert sidecar['EchoTime'] == echo_metadata['EchoTime']
