from pathlib import Path

import nibabel as nb
import nitransforms as nt
import numpy as np
import pandas as pd
import pytest
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from nipype.pipeline import engine as pe
from niworkflows.interfaces.itk import MCFLIRT2ITK
from scipy.spatial.transform import Rotation

from fmriprep.interfaces import confounds
from fmriprep.utils.transforms import volreg_to_ras


def test_RenameACompCor(tmp_path, data_dir):
    renamer = pe.Node(confounds.RenameACompCor(), name='renamer', base_dir=str(tmp_path))
    renamer.inputs.components_file = data_dir / 'acompcor_truncated.tsv'
    renamer.inputs.metadata_file = data_dir / 'component_metadata_truncated.tsv'

    res = renamer.run()

    target_components = Path.read_text(data_dir / 'acompcor_renamed.tsv')
    target_meta = Path.read_text(data_dir / 'component_metadata_renamed.tsv')
    renamed_components = Path(res.outputs.components_file).read_text()
    renamed_meta = Path(res.outputs.metadata_file).read_text()
    assert renamed_components == target_components
    assert renamed_meta == target_meta


def test_FilterDropped(tmp_path, data_dir):
    filt = pe.Node(confounds.FilterDropped(), name='filt', base_dir=str(tmp_path))
    filt.inputs.in_file = data_dir / 'component_metadata_truncated.tsv'

    res = filt.run()

    target_meta = Path.read_text(data_dir / 'component_metadata_filtered.tsv')
    filtered_meta = Path(res.outputs.out_file).read_text()
    assert filtered_meta == target_meta


def _as_oblique(img):
    """The image with its affine tilted by 0.2 rad about the RAS x axis, through its center."""
    center = (img.affine @ np.r_[(np.array(img.shape[:3]) - 1) / 2, 1])[:3]
    R = Rotation.from_rotvec([0.2, 0.0, 0.0]).as_matrix()
    tilt = nb.affines.from_matvec(R, center - R @ center)
    return nb.Nifti1Image(np.asanyarray(img.dataobj), tilt @ img.affine, img.header)


def _volreg_columns(motion_tsv):
    """AFNIMotionParams output in 3dvolreg's -1Dfile order, signs and units."""
    derived = pd.read_csv(motion_tsv, sep='\t')
    assert list(derived.columns) == ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']
    # 3dvolreg's axes are L, P and S
    derived[['trans_x', 'trans_y', 'rot_x', 'rot_y']] *= -1
    rot = np.rad2deg(derived[['rot_z', 'rot_x', 'rot_y']].to_numpy())
    return np.hstack((rot, derived[['trans_z', 'trans_x', 'trans_y']].to_numpy()))


def _as_ail(img):
    """The image stored as AIL: L/R on the last voxel axis, with a positive determinant."""
    return img.as_reoriented(ornt_transform(io_orientation(img.affine), axcodes2ornt('AIL')))


@pytest.mark.parametrize(
    ('volreg_dir', 'transform'),
    [
        pytest.param('volreg_large_motion', None, id='las'),
        pytest.param('volreg_large_motion_ail', _as_ail, id='ail'),
        pytest.param('volreg_large_motion_oblique', _as_oblique, id='oblique'),
    ],
)
def test_AFNIMotionParams(tmp_path, data_dir, volreg_dir, transform):
    """AFNIMotionParams reproduces 3dvolreg's -1Dfile from 3dvolreg's -1Dmatrix_save.

    The transform comes from 3dvolreg's own matrices through nitransforms, not
    from VolregToITK, so this does not depend on fMRIPrep's conversion code.
    """
    boldref_file = data_dir / 'sub-01_task-mixedgamblestask_run-01_desc-hmc_boldref.nii.gz'
    if transform is not None:
        boldref = transform(nb.load(boldref_file))
        boldref_file = tmp_path / 'boldref.nii.gz'
        boldref.to_filename(boldref_file)

    volreg_out = data_dir / volreg_dir
    xfm_file = tmp_path / 'hmc.txt'
    nt.linear.load(
        volreg_out / 'volreg.aff12.1D', fmt='afni', reference=boldref_file, moving=boldref_file
    ).to_filename(xfm_file, fmt='itk')

    motion = pe.Node(
        confounds.AFNIMotionParams(xfm_file=str(xfm_file), boldref_file=str(boldref_file)),
        name='afni_motion',
        base_dir=str(tmp_path),
    )
    derived = _volreg_columns(motion.run().outputs.out_file)

    # 3dvolreg's -1Dfile columns: roll pitch yaw (deg), dS dL dP (mm)
    oned = np.loadtxt(volreg_out / 'volreg.1D')
    # -1Dmatrix_save has 6 significant digits, which leaves about 5e-5 deg and 7e-5 mm
    assert np.allclose(derived[:, :3], oned[:, :3], atol=2e-4)
    assert np.allclose(derived[:, 3:], oned[:, 3:], atol=1e-3)


def test_AFNIMotionParams_mcflirt_transforms(tmp_path, data_dir):
    """With transforms from MCFLIRT, as when --hmc 3dvolreg reuses precomputed ones,
    the parameters still describe the transforms."""
    boldref_file = data_dir / 'sub-01_task-mixedgamblestask_run-01_desc-hmc_boldref.nii.gz'
    mcflirt_out = data_dir / 'mcflirt_large_motion'
    fsl2itk = pe.Node(
        MCFLIRT2ITK(
            in_files=[str(mat) for mat in sorted(mcflirt_out.glob('MAT_*'))],
            in_reference=str(boldref_file),
            in_source=str(boldref_file),
        ),
        name='fsl2itk',
        base_dir=str(tmp_path),
    )
    xfm_file = fsl2itk.run().outputs.out_file

    motion = pe.Node(
        confounds.AFNIMotionParams(xfm_file=xfm_file, boldref_file=str(boldref_file)),
        name='afni_motion',
        base_dir=str(tmp_path),
    )
    oned = _volreg_columns(motion.run().outputs.out_file)

    # MCFLIRT's matrices are rigid only to their 6 printed decimals
    assert np.allclose(
        volreg_to_ras(oned, nb.load(boldref_file)), nt.linear.load(xfm_file).matrix, atol=1e-3
    )


@pytest.mark.parametrize('axcodes', ['LAS', 'RAS', 'AIL', 'PLS'])
def test_AFNIMotionParams_ras(tmp_path, data_dir, axcodes):
    """Columns are RAS+ translations and right-handed rotations about RAS+ axes,
    of the correction that maps each volume onto the reference, however the boldref is stored.
    """
    boldref = nb.load(data_dir / 'sub-01_task-mixedgamblestask_run-01_desc-hmc_boldref.nii.gz')
    boldref_file = tmp_path / 'boldref.nii.gz'
    boldref.as_reoriented(
        ornt_transform(io_orientation(boldref.affine), axcodes2ornt(axcodes))
    ).to_filename(boldref_file)

    translation = np.eye(4)
    translation[:3, 3] = [1.0, 2.0, 3.0]
    rotations = [np.eye(4) for _ in range(3)]
    for axis, rotation in enumerate(rotations):
        rotation[:3, :3] = Rotation.from_rotvec(0.05 * np.eye(3)[axis]).as_matrix()
    corrections = np.stack([translation, *rotations])

    # nitransforms' affines map reference coordinates to volume coordinates
    xfm_file = tmp_path / 'hmc.txt'
    nt.linear.LinearTransformsMapping(
        np.linalg.inv(corrections), reference=boldref_file
    ).to_filename(xfm_file, fmt='itk')

    motion = pe.Node(
        confounds.AFNIMotionParams(xfm_file=str(xfm_file), boldref_file=str(boldref_file)),
        name='afni_motion',
        base_dir=str(tmp_path),
    )
    derived = pd.read_csv(motion.run().outputs.out_file, sep='\t')
    trans = derived[['trans_x', 'trans_y', 'trans_z']].to_numpy()
    rot = derived[['rot_x', 'rot_y', 'rot_z']].to_numpy()

    assert np.allclose(trans[0], [1.0, 2.0, 3.0])
    assert np.allclose(rot, np.r_[[np.zeros(3)], 0.05 * np.eye(3)])


@pytest.mark.parametrize('n_vols', [20, 100])
@pytest.mark.parametrize('skip_vols', [0, 3])
@pytest.mark.parametrize('tr_source', ['input', 'header', 'header-msec'])
def test_CosineBasis_matches_tcompcor(tmp_path, n_vols, skip_vols, tr_source):
    from niworkflows.interfaces.patches import RobustTCompCor

    rng = np.random.default_rng(0)
    img = nb.Nifti1Image(rng.random((8, 8, 8, n_vols), dtype=np.float32), np.eye(4))
    if tr_source == 'header-msec':
        img.header.set_xyzt_units('mm', 'msec')
        img.header['pixdim'][4] = 2000
    else:
        img.header.set_xyzt_units('mm', 'sec')
        img.header['pixdim'][4] = 2
    in_file = str(tmp_path / 'bold.nii.gz')
    img.to_filename(in_file)
    tr_kwargs = {'repetition_time': 2.0} if tr_source == 'input' else {}

    tcc_dir = tmp_path / 'tcc'
    tcc_dir.mkdir()
    tcc = pe.Node(
        RobustTCompCor(
            realigned_file=in_file,
            pre_filter='cosine',
            save_pre_filter=True,
            ignore_initial_volumes=skip_vols,
            percentile_threshold=0.02,
            failure_mode='NaN',
            num_components=1,
            **tr_kwargs,
        ),
        name='tcc',
        base_dir=str(tcc_dir),
    ).run()
    cos = pe.Node(
        confounds.CosineBasis(in_file=in_file, skip_vols=skip_vols, **tr_kwargs),
        name='cos',
        base_dir=str(tmp_path),
    ).run()

    assert Path(cos.outputs.out_file).read_text() == Path(tcc.outputs.pre_filter_file).read_text()


def test_MergeConfounds(tmp_path):
    pd.DataFrame({'a': [1.0, 2.0, 3.0]}).to_csv(tmp_path / 'a.tsv', sep='\t', index=False)
    pd.DataFrame({'b': [4.0, np.nan, 6.0]}).to_csv(
        tmp_path / 'b.tsv', sep='\t', index=False, na_rep='n/a'
    )

    res = pe.Node(
        confounds.MergeConfounds(
            numinputs=2,
            in1=str(tmp_path / 'a.tsv'),
            in2=str(tmp_path / 'b.tsv'),
            metadata1={'a': {'Method': 'A'}},
            metadata2={'b': {'Method': 'B'}},
        ),
        name='merge',
        base_dir=str(tmp_path),
    ).run()

    merged = pd.read_csv(res.outputs.out_file, sep='\t')
    assert list(merged.columns) == ['a', 'b']
    assert merged['a'].tolist() == [1.0, 2.0, 3.0]
    assert merged['b'].isna().tolist() == [False, True, False]
    assert 'n/a' in Path(res.outputs.out_file).read_text()
    assert res.outputs.out_metadata == {'a': {'Method': 'A'}, 'b': {'Method': 'B'}}


def test_MergeConfounds_row_mismatch(tmp_path):
    pd.DataFrame({'a': [1.0, 2.0, 3.0]}).to_csv(tmp_path / 'a.tsv', sep='\t', index=False)
    pd.DataFrame({'b': [4.0, 5.0]}).to_csv(tmp_path / 'b.tsv', sep='\t', index=False)

    merge = confounds.MergeConfounds(
        numinputs=2, in1=str(tmp_path / 'a.tsv'), in2=str(tmp_path / 'b.tsv')
    )
    with pytest.raises(ValueError, match='rows'):
        merge.run(cwd=str(tmp_path))


def test_MergeConfounds_duplicate_column(tmp_path):
    pd.DataFrame({'a': [1.0, 2.0, 3.0]}).to_csv(tmp_path / 'a.tsv', sep='\t', index=False)
    pd.DataFrame({'a': [4.0, 5.0, 6.0]}).to_csv(tmp_path / 'b.tsv', sep='\t', index=False)

    merge = confounds.MergeConfounds(
        numinputs=2, in1=str(tmp_path / 'a.tsv'), in2=str(tmp_path / 'b.tsv')
    )
    with pytest.raises(ValueError, match='Repeated confounds columns'):
        merge.run(cwd=str(tmp_path))


def test_MergeConfounds_duplicate_metadata(tmp_path):
    pd.DataFrame({'a': [1.0, 2.0, 3.0]}).to_csv(tmp_path / 'a.tsv', sep='\t', index=False)
    pd.DataFrame({'b': [4.0, 5.0, 6.0]}).to_csv(tmp_path / 'b.tsv', sep='\t', index=False)

    merge = confounds.MergeConfounds(
        numinputs=2,
        in1=str(tmp_path / 'a.tsv'),
        in2=str(tmp_path / 'b.tsv'),
        metadata1={'a': {'Method': 'A'}},
        metadata2={'a': {'Method': 'B'}},
    )
    with pytest.raises(ValueError, match='Repeated confounds metadata'):
        merge.run(cwd=str(tmp_path))
