import logging

import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest
from nibabel.eulerangles import euler2mat
from nibabel.volumeutils import shape_zoom_affine
from nipype.pipeline import engine as pe
from niworkflows.interfaces.header import ValidateImage
from traits.api import TraitError

from fmriprep.interfaces.resampling import (
    CheckFieldmapGrid,
    ReconstructFieldmap,
    ReconstructGradient,
    ReduceSeries,
    ResampleSeries,
    ResampleTemplate,
    UpsampleToZooms,
)


def _image(path, zooms):
    shape = tuple(round(48 * 2.4 / zoom) for zoom in zooms)
    nb.Nifti1Image(
        np.random.default_rng(0).random(shape, dtype='float32'),
        np.diag((*zooms, 1.0)),
    ).to_filename(path)
    return str(path)


@pytest.mark.parametrize(
    ('natives', 'requested', 'expected'),
    [
        pytest.param([(2.4, 2.4, 2.4)] * 2, (1.2, 1.2, 1.2), (1.2, 1.2, 1.2), id='every_axis'),
        pytest.param([(3.0, 3.0, 4.0)] * 2, (1.2, 1.2, 1.2), (1.2, 1.2, 1.2), id='anisotropic'),
        pytest.param([(1.0, 1.0, 2.0)] * 2, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), id='coarse_axis'),
        pytest.param([(1.0, 1.0, 2.0)] * 2, (1.0, 1.0, 1.2), (1.0, 1.0, 1.2), id='aniso_target'),
        # Axes finer than requested are held, as is the finest image of the group
        pytest.param([(2.0, 2.0, 0.8)] * 2, (1.2, 1.2, 1.2), (1.2, 1.2, 0.8), id='one_axis_held'),
        pytest.param([(1.0, 1.0, 2.0)] * 2, (1.2, 1.2, 1.2), (1.0, 1.0, 1.2), id='two_axes_held'),
        pytest.param(
            [(2.4, 2.4, 2.4), (0.8, 0.8, 0.8)],
            (1.2, 1.2, 1.2),
            (0.8, 0.8, 0.8),
            id='finest_image_held',
        ),
    ],
)
def test_UpsampleToZooms(tmp_path, natives, requested, expected):
    """Images are regridded toward the target, covering the acquired field of view."""
    in_files = [_image(tmp_path / f'input{i}.nii.gz', native) for i, native in enumerate(natives)]

    upsample = pe.Node(
        UpsampleToZooms(in_files=in_files, target_zooms=requested),
        name='upsample',
        base_dir=tmp_path,
    )
    ret = upsample.run()

    assert ret.outputs.out_files == [
        str(tmp_path / f'upsample/input{i}_upsampled.nii.gz') for i in range(len(natives))
    ]
    extent = np.array(natives[0]) * nb.load(in_files[0]).shape
    for out_file in ret.outputs.out_files:
        out_img = nb.load(out_file)
        zooms = np.array(out_img.header.get_zooms()[:3])
        assert np.allclose(zooms, expected)
        # The field of view is covered, to within a voxel of the finer grid
        # No new behavior here; just verifying that niworkflows' resample_by_spacing
        # meets our needs
        assert np.allclose(zooms * out_img.shape, extent, atol=zooms)


@pytest.mark.parametrize(
    'natives',
    [
        pytest.param([(0.8, 0.8, 0.8)] * 2, id='every_axis_finer'),
        pytest.param([(1.2, 1.2, 1.2)] * 2, id='every_axis_equal'),
    ],
)
def test_UpsampleToZooms_passthrough(tmp_path, caplog, natives):
    """Images with no axis to refine are passed through as a group."""
    in_files = [_image(tmp_path / f'input{i}.nii.gz', native) for i, native in enumerate(natives)]

    upsample = pe.Node(
        UpsampleToZooms(in_files=in_files, target_zooms=(1.2, 1.2, 1.2)),
        name='upsample',
        base_dir=tmp_path,
    )
    with caplog.at_level(logging.WARNING, logger='nipype.interface'):
        ret = upsample.run()

    assert ret.outputs.out_files == in_files
    assert 'Skipping upsampling' in caplog.text


@pytest.mark.parametrize(('tolerance', 'upsampled'), [(1e-3, False), (1e-5, True)])
def test_UpsampleToZooms_tolerance(tmp_path, tolerance, upsampled):
    """``tolerance`` sets how much coarser than the target an image must be to be upsampled."""
    in_files = [_image(tmp_path / f'input{i}.nii.gz', (1.2005, 1.2005, 1.2005)) for i in range(2)]

    upsample = pe.Node(
        UpsampleToZooms(in_files=in_files, target_zooms=(1.2, 1.2, 1.2), tolerance=tolerance),
        name='upsample',
        base_dir=tmp_path,
    )

    assert (upsample.run().outputs.out_files != in_files) is upsampled


def _to_itk(path, translation=(0.0, 0.0, 0.0)):
    matrix = np.eye(4)
    matrix[:3, 3] = translation
    nt.linear.Affine(matrix).to_filename(path, fmt='itk')
    return str(path)


@pytest.mark.parametrize(
    'indices',
    [
        pytest.param(None, id='all'),
        pytest.param([True, False, True, False], id='subset'),
        pytest.param([False, True, False, False], id='single'),
    ],
)
def test_ResampleTemplate(tmp_path, indices):
    """Images are scaled, then their voxelwise median is taken on the reference grid."""
    rng = np.random.default_rng(0)
    data = rng.random((4, 16, 16, 16), dtype='float32')
    scales = [2.0, 1.0, 0.5, 4.0]

    in_files, transforms, scale_files = [], [], []
    for i, (volume, scale) in enumerate(zip(data, scales, strict=True)):
        in_files.append(str(tmp_path / f'input{i}.nii.gz'))
        nb.Nifti1Image(volume, np.eye(4)).to_filename(in_files[-1])
        transforms.append(_to_itk(tmp_path / f'xfm{i}.txt'))
        scale_files.append(str(tmp_path / f'is{i}.txt'))
        np.savetxt(scale_files[-1], [scale])

    median = ResampleTemplate(
        in_files=in_files,
        transforms=transforms,
        reference=in_files[0],
        intensity_scales=scale_files,
    )
    if indices is not None:
        median.inputs.indices = indices
    out_file = median.run(cwd=tmp_path).outputs.out_file

    selected = np.flatnonzero(indices) if indices is not None else range(len(data))
    expected = np.median([data[i] * scales[i] for i in selected], axis=0)
    assert np.allclose(nb.load(out_file).get_fdata(), expected, atol=1e-4)


def test_ResampleTemplate_transform(tmp_path):
    """Transforms map each image onto the reference, as run-to-template transforms do."""
    data = np.random.default_rng(0).random((16, 16, 16), dtype='float32')
    reference = str(tmp_path / 'reference.nii.gz')
    nb.Nifti1Image(data, np.eye(4)).to_filename(reference)

    # The same brain, displaced by 4mm along x
    shifted = np.eye(4)
    shifted[0, 3] = 4.0
    moved = str(tmp_path / 'moved.nii.gz')
    nb.Nifti1Image(data, shifted).to_filename(moved)

    out_file = (
        ResampleTemplate(
            in_files=[moved],
            transforms=[_to_itk(tmp_path / 'xfm.txt', translation=(4.0, 0.0, 0.0))],
            reference=reference,
        )
        .run(cwd=tmp_path)
        .outputs.out_file
    )

    assert np.allclose(nb.load(out_file).get_fdata(), data, atol=1e-4)


def _ras(img):
    """RAS coordinates of every voxel of an image, along a trailing axis."""
    ijk = np.indices(img.shape[:3], dtype=float).reshape(3, -1).T
    return nb.affines.apply_affine(img.affine, ijk).reshape(*img.shape[:3], 3)


def _grid(span, zoom):
    """Isotropic RAS grid spanning -span..+span mm."""
    affine = nb.affines.from_matvec(np.eye(3) * zoom, np.full(3, -span))
    return nb.Nifti1Image(np.zeros((int(2 * span / zoom) + 1,) * 3, dtype='f4'), affine)


def _ramp_coefficients(path):
    """Write coefficients equal to each knot's x coordinate, on 4 mm knots over -40..+40 mm.

    Cubic B-splines reproduce linear functions, so the field is f(x, y, z) = x
    (Hz) for points more than one knot spacing inside the lattice.
    """
    knots = _grid(span=40.0, zoom=4.0)
    nb.Nifti1Image(_ras(knots)[..., 0].astype('f4'), knots.affine).to_filename(path)
    return str(path)


def test_ReconstructFieldmap(tmp_path):
    """A linear coefficient grid yields the linear field in the interior of the lattice."""
    target = _grid(span=20.0, zoom=2.0)
    target.to_filename(tmp_path / 'target.nii.gz')

    node = pe.Node(
        ReconstructFieldmap(
            in_coeffs=[_ramp_coefficients(tmp_path / 'coeffs.nii.gz')],
            target_ref_file=str(tmp_path / 'target.nii.gz'),
            transforms=[_to_itk(tmp_path / 'identity.txt')],
        ),
        name='reconstruct',
        base_dir=tmp_path,
    )
    fieldmap = nb.load(node.run().outputs.out_file)

    assert fieldmap.shape == target.shape
    assert np.allclose(fieldmap.affine, target.affine)
    np.testing.assert_allclose(np.asanyarray(fieldmap.dataobj), _ras(target)[..., 0], atol=1e-4)


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.eye(4)
    matrix[:2, :2] = [[c, -s], [s, c]]
    return matrix


@pytest.mark.parametrize(
    ('theta', 'expected'),
    [
        pytest.param(0.0, (1.0, 0.0, 0.0), id='aligned'),
        pytest.param(np.pi / 6, (np.cos(np.pi / 6), -np.sin(np.pi / 6), 0.0), id='rotated'),
    ],
)
def test_ReconstructGradient(tmp_path, theta, expected):
    """The gradient of a ramp is its slope, expressed along the BOLD reference's axes."""
    target = _grid(span=20.0, zoom=2.0)
    target.to_filename(tmp_path / 'target.nii.gz')
    # The file holds the inverse of the transform mapping BOLD reference points into the fieldmap
    epi2fmap = nt.linear.Affine(_rot_z(theta))
    nt.linear.Affine(np.linalg.inv(epi2fmap.matrix)).to_filename(
        tmp_path / 'run2fmap.txt', fmt='itk'
    )

    node = pe.Node(
        ReconstructGradient(
            in_coeffs=[_ramp_coefficients(tmp_path / 'coeffs.nii.gz')],
            target_ref_file=str(tmp_path / 'target.nii.gz'),
            transforms=[_to_itk(tmp_path / 'identity.txt')],
            epi2fmap_xfm=str(tmp_path / 'run2fmap.txt'),
        ),
        name='gradient',
        base_dir=tmp_path,
    )
    gradient = nb.load(node.run().outputs.out_file)

    assert gradient.shape == (*target.shape, 1, 3)
    interior = np.abs(_ras(target)).max(axis=-1) <= 30.0
    data = gradient.dataobj[..., 0, :]
    np.testing.assert_allclose(
        data[interior], np.broadcast_to(expected, (interior.sum(), 3)), atol=1e-4
    )


def _series(tmp_path):
    """A small positive 4D series, a zero fieldmap and a constant gradient along j."""
    rng = np.random.default_rng(1)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (12, 12, 12)
    nb.Nifti1Image(1 + rng.random((*shape, 3), dtype='float32'), affine).to_filename(
        tmp_path / 'bold.nii.gz'
    )
    nb.Nifti1Image(np.zeros(shape, dtype='f4'), affine).to_filename(tmp_path / 'ref.nii.gz')
    nb.Nifti1Image(np.zeros(shape, dtype='f4'), affine).to_filename(tmp_path / 'fmap.nii.gz')
    gradient = np.zeros((*shape, 1, 3), dtype='f4')
    gradient[..., 0, 1] = 0.02  # Hz/mm along j
    nb.Nifti1Image(gradient, affine).to_filename(tmp_path / 'grad.nii.gz')


def _resample(tmp_path, **kwargs):
    node = pe.Node(
        ResampleSeries(
            in_file=str(tmp_path / 'bold.nii.gz'),
            ref_file=str(tmp_path / 'ref.nii.gz'),
            transforms=[_to_itk(tmp_path / 'identity.txt')],
            fieldmap=str(tmp_path / 'fmap.nii.gz'),
            pe_dir='j',
            ro_time=0.05,
            order=1,
            **kwargs,
        ),
        name='resample',
        base_dir=tmp_path,
    )
    return np.asanyarray(nb.load(node.run().outputs.out_file).dataobj)


def test_ResampleSeries_fieldmap_gradient(tmp_path):
    """A fieldmap gradient scales each voxel by 1 + readout time * gradient (Hz/mm * mm)."""
    _series(tmp_path)
    original = np.asanyarray(nb.load(tmp_path / 'bold.nii.gz').dataobj)

    modulated = _resample(tmp_path, fieldmap_gradient=str(tmp_path / 'grad.nii.gz'))

    # 0.05 s * 0.02 Hz/mm * 2 mm per voxel
    np.testing.assert_allclose(
        modulated[2:-2, 2:-2, 2:-2], original[2:-2, 2:-2, 2:-2] * 1.002, rtol=1e-4
    )


def test_ResampleSeries_no_gradient(tmp_path):
    """Without a fieldmap gradient, a zero fieldmap leaves the series unmodulated."""
    _series(tmp_path)
    original = np.asanyarray(nb.load(tmp_path / 'bold.nii.gz').dataobj)

    unmodulated = _resample(tmp_path)

    np.testing.assert_allclose(
        unmodulated[2:-2, 2:-2, 2:-2], original[2:-2, 2:-2, 2:-2], rtol=1e-4
    )


@pytest.mark.parametrize('pe_dir', ['i', 'i-', 'j', 'j-'])
def test_ResampleSeries_stored_flipped(tmp_path, pe_dir):
    """A series stored with i reversed resamples like its RAS copy."""
    rng = np.random.default_rng(2)
    shape = (12, 12, 12)
    data = 1 + rng.random((*shape, 3), dtype='float32')

    # Lopsided mesh to avoid symmetry
    i, j, k = np.meshgrid(*(np.linspace(-3, 5, n) for n in shape))
    # Silly nonlinear field
    field = 20 * (i**3 + j**2 - k**2 + i * j * k)
    gradient = np.stack(np.gradient(field, 2.0), axis=-1).reshape(*shape, 1, 3)

    ras = shape_zoom_affine(shape, [2.0, 2.0, 2.0], x_flip=False)
    las = shape_zoom_affine(shape, [2.0, 2.0, 2.0], x_flip=True)
    ref_file, fieldmap, fieldmap_gradient = (
        str(tmp_path / f'{name}.nii.gz') for name in ('ref', 'fmap', 'grad')
    )
    nb.Nifti1Image(np.zeros(shape, dtype='f4'), ras).to_filename(ref_file)
    nb.Nifti1Image(field.astype('f4'), ras).to_filename(fieldmap)
    nb.Nifti1Image(gradient.astype('f4'), ras).to_filename(fieldmap_gradient)

    transforms = [_to_itk(tmp_path / 'identity.txt')]

    # The same physical phase encoding, stored along a flipped i axis
    las_dir = {'i': 'i-', 'i-': 'i'}.get(pe_dir, pe_dir)
    results = []
    for name, affine, array, code in (
        ('ras', ras, data, pe_dir),
        ('las', las, data[::-1], las_dir),
    ):
        in_file = str(tmp_path / f'{name}.nii.gz')
        nb.Nifti1Image(array, affine).to_filename(in_file)
        node = pe.Node(
            ResampleSeries(
                in_file=in_file,
                ref_file=ref_file,
                transforms=transforms,
                fieldmap=fieldmap,
                fieldmap_gradient=fieldmap_gradient,
                pe_dir=code,
                ro_time=0.05,
                order=1,
            ),
            name=f'resample_{name}',
            base_dir=tmp_path,
        )
        results.append(nb.load(node.run().outputs.out_file).dataobj)

    assert not np.allclose(results[0], data, atol=1e-2)
    np.testing.assert_array_equal(results[1], results[0])


def _smooth_field(rng, shape, amplitude=20.0):
    """A smooth random field (Hz), so linear interpolation is accurate."""
    grids = np.meshgrid(*(np.linspace(0, np.pi, n) for n in shape), indexing='ij')
    phases = rng.uniform(0, np.pi, size=3)
    return (
        amplitude
        * np.sin(grids[0] + phases[0])
        * np.cos(grids[1] + phases[1])
        * np.sin(grids[2] + phases[2])
    ).astype('f4')


@pytest.mark.parametrize('pe_dir', ['i', 'i-', 'j', 'j-'])
def test_ResampleSeries_dynamic_fieldmap_las(tmp_path, pe_dir):
    """A 4D fieldmap on the grid of a series stored LAS is used as stored.

    Without head motion, the same field for every volume matches a 3D fieldmap.
    """
    rng = np.random.default_rng(3)
    shape = (12, 14, 10)
    las = nb.affines.from_matvec(np.diag([-2.0, 2.0, 2.0]), [2.0 * (shape[0] - 1), 0, 0])
    field = _smooth_field(rng, shape)
    nb.Nifti1Image(rng.random((*shape, 2), dtype='f4'), las).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(field, las).to_filename(tmp_path / 'fmap3d.nii.gz')
    nb.Nifti1Image(np.stack([field] * 2, axis=-1), las).to_filename(tmp_path / 'fmap4d.nii.gz')

    outputs = {}
    for name in ('fmap3d', 'fmap4d'):
        result = ResampleSeries(
            in_file=str(tmp_path / 'bold.nii.gz'),
            ref_file=str(tmp_path / 'bold.nii.gz'),
            fieldmap=str(tmp_path / f'{name}.nii.gz'),
            fieldmap_space='target' if name == 'fmap3d' else 'source',
            pe_dir=pe_dir,
            ro_time=0.05,
            order=1,
            mode='nearest',
        ).run(cwd=tmp_path)
        outputs[name] = np.asanyarray(nb.load(result.outputs.out_file).dataobj)

    np.testing.assert_allclose(outputs['fmap4d'], outputs['fmap3d'], atol=1e-5)


def test_ResampleSeries_dynamic_jacobian(tmp_path):
    """With a 4D fieldmap, each volume is scaled by the Jacobian of its own field."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (12, 12, 12)
    slopes = [2.0, -4.0]  # Hz per voxel along j
    ramp = np.indices(shape, dtype='f4')[1]
    nb.Nifti1Image(np.ones((*shape, 2), dtype='f4'), affine).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(np.stack([s * ramp for s in slopes], axis=-1), affine).to_filename(
        tmp_path / 'fmap.nii.gz'
    )

    result = ResampleSeries(
        in_file=str(tmp_path / 'bold.nii.gz'),
        ref_file=str(tmp_path / 'bold.nii.gz'),
        fieldmap=str(tmp_path / 'fmap.nii.gz'),
        fieldmap_space='source',
        fieldmap_gradient='estimate',
        pe_dir='j',
        ro_time=0.05,
        order=1,
        mode='nearest',
    ).run(cwd=tmp_path)

    modulated = np.asanyarray(nb.load(result.outputs.out_file).dataobj)
    np.testing.assert_allclose(
        modulated, np.broadcast_to([1 + 0.05 * s for s in slopes], modulated.shape), atol=1e-5
    )


def test_ResampleSeries_4d_fieldmap_needs_source(tmp_path):
    """A 4D fieldmap is not a target-space field: fieldmap_space must say 'source'."""
    shape = (12, 12, 12)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nb.Nifti1Image(np.ones((*shape, 2), dtype='f4'), affine).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(np.ones((*shape, 2), dtype='f4'), affine).to_filename(tmp_path / 'fmap.nii.gz')

    with pytest.raises(ValueError, match='target-space fieldmap'):
        ResampleSeries(
            in_file=str(tmp_path / 'bold.nii.gz'),
            ref_file=str(tmp_path / 'bold.nii.gz'),
            fieldmap=str(tmp_path / 'fmap.nii.gz'),
            pe_dir='j',
            ro_time=0.05,
        ).run(cwd=tmp_path)


@pytest.mark.parametrize('pe_dir', ['i', 'i-', 'j', 'j-'])
def test_ResampleSeries_dynamic_jacobian_stored_flipped(tmp_path, pe_dir):
    """A series and its 4D fieldmap stored with i reversed resample like their RAS copies.

    The gradient for the Jacobian is estimated from each field as stored.
    """
    rng = np.random.default_rng(5)
    shape = (12, 14, 10)
    ras = np.diag([2.0, 2.0, 2.0, 1.0])
    las = ras @ nb.affines.from_matvec(np.diag([-1, 1, 1]), [shape[0] - 1, 0, 0])
    data = rng.random((*shape, 2), dtype='f4')
    fields = np.stack([_smooth_field(rng, shape), _smooth_field(rng, shape)], axis=-1)
    nb.Nifti1Image(np.zeros(shape, dtype='f4'), ras).to_filename(tmp_path / 'ref.nii.gz')

    outputs = []
    for name, affine, flip, code in (
        ('ras', ras, slice(None), pe_dir),
        # The same physical phase encoding, stored along a flipped i axis
        ('las', las, slice(None, None, -1), {'i': 'i-', 'i-': 'i'}.get(pe_dir, pe_dir)),
    ):
        nb.Nifti1Image(data[flip], affine).to_filename(tmp_path / f'bold_{name}.nii.gz')
        nb.Nifti1Image(fields[flip], affine).to_filename(tmp_path / f'fmap_{name}.nii.gz')
        result = ResampleSeries(
            in_file=str(tmp_path / f'bold_{name}.nii.gz'),
            ref_file=str(tmp_path / 'ref.nii.gz'),
            fieldmap=str(tmp_path / f'fmap_{name}.nii.gz'),
            fieldmap_space='source',
            fieldmap_gradient='estimate',
            pe_dir=code,
            ro_time=0.05,
            order=1,
            mode='nearest',
        ).run(cwd=tmp_path)
        outputs.append(np.asanyarray(nb.load(result.outputs.out_file).dataobj))

    np.testing.assert_allclose(outputs[1], outputs[0], atol=1e-5)


def test_ResampleSeries_source_fieldmap_3d(tmp_path):
    """A 3D source-space fieldmap corrects a 3D image as one volume of a series."""
    rng = np.random.default_rng(7)
    shape = (12, 14, 10)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    data = rng.random((*shape, 2), dtype='f4')
    fields = np.stack([_smooth_field(rng, shape), _smooth_field(rng, shape)], axis=-1)
    nb.Nifti1Image(data, affine).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(fields, affine).to_filename(tmp_path / 'fmap.nii.gz')

    kwargs = {
        'fieldmap_gradient': 'estimate',
        'pe_dir': 'j-',
        'ro_time': 0.05,
        'order': 1,
        'mode': 'nearest',
    }
    series = ResampleSeries(
        in_file=str(tmp_path / 'bold.nii.gz'),
        ref_file=str(tmp_path / 'bold.nii.gz'),
        fieldmap=str(tmp_path / 'fmap.nii.gz'),
        fieldmap_space='source',
        **kwargs,
    ).run(cwd=tmp_path)
    expected = np.asanyarray(nb.load(series.outputs.out_file).dataobj)

    for vol in range(2):
        nb.Nifti1Image(data[..., vol], affine).to_filename(tmp_path / f'bold_{vol}.nii.gz')
        nb.Nifti1Image(fields[..., vol], affine).to_filename(tmp_path / f'fmap_{vol}.nii.gz')
        result = ResampleSeries(
            in_file=str(tmp_path / f'bold_{vol}.nii.gz'),
            ref_file=str(tmp_path / f'bold_{vol}.nii.gz'),
            fieldmap=str(tmp_path / f'fmap_{vol}.nii.gz'),
            fieldmap_space='source',
            **kwargs,
        ).run(cwd=tmp_path)
        volume = np.asanyarray(nb.load(result.outputs.out_file).dataobj)
        np.testing.assert_allclose(volume, expected[..., vol], atol=1e-5)


N_FRAMES = 8


def _motion_series(tmp_path, data=None, affine=None, ref_affine=None, ref_shape=None):
    """Write an 8-frame series, its head-motion transforms and a reference grid.

    Head positions: frames 3 and 5 move 1 mm, frame 6 rotates 2 degrees.
    Relative to frame 1, frames 1, 2, 4 and 7 stay within 0.5 mm.
    """
    if data is None:
        data = np.arange(2 * 3 * 4 * N_FRAMES, dtype='int16').reshape((2, 3, 4, N_FRAMES))
    if affine is None:
        affine = np.diag([2.0, 2.0, 3.0, 1.0])
    ref_affine = affine if ref_affine is None else ref_affine
    ref_shape = data.shape[:3] if ref_shape is None else ref_shape
    # Distinct header codes, to check that they are kept
    series = nb.Nifti1Image(data, affine)
    series.set_sform(affine, code=1)
    series.set_qform(affine, code=1)
    series.header.set_xyzt_units('mm', 'sec')
    series.to_filename(tmp_path / 'series.nii.gz')
    ref = nb.Nifti1Image(np.zeros(ref_shape, dtype='f4'), ref_affine)
    ref.set_sform(ref_affine, code=4)
    ref.set_qform(ref_affine, code=3)
    ref.header.set_xyzt_units('mm')
    ref.to_filename(tmp_path / 'ref.nii.gz')

    matrices = np.tile(np.eye(4), (N_FRAMES, 1, 1))
    matrices[:, 0, 3] = 0.1
    matrices[3, 0, 3] = 1.1
    matrices[5, 1, 3] = 1.0
    angle = np.deg2rad(2.0)
    matrices[6, :2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    nt.linear.LinearTransformsMapping(matrices).to_filename(tmp_path / 'hmc.txt', fmt='itk')
    return data, affine, matrices


def _codes(img):
    """Header codes and spatial unit that identify the space an image is in."""
    return (
        img.get_sform(coded=True)[1],
        img.get_qform(coded=True)[1],
        img.header.get_xyzt_units()[0],
    )


def _reduce(tmp_path, **kwargs):
    kwargs.setdefault('in_file', str(tmp_path / 'series.nii.gz'))
    return ReduceSeries(**kwargs).run(cwd=str(tmp_path)).outputs


@pytest.mark.parametrize(
    ('kwargs', 'indices'),
    [
        pytest.param({'method': 'mean'}, [1, 2, 3, 4, 5, 6, 7], id='mean'),
        pytest.param({'method': 'first'}, [1], id='first'),
        pytest.param({'method': 'early'}, [1, 2, 4, 7], id='early'),
        pytest.param({'method': 'early', 'n_vols': 3}, [1, 2], id='early_window'),
        pytest.param({'method': 'early', 'max_rmsd': 1.2}, [1, 2, 3, 4, 5, 7], id='early_loose'),
    ],
)
def test_ReduceSeries_selection(tmp_path, kwargs, indices):
    """Frames after the dummy scans are selected and averaged; rotation counts as motion."""
    data, affine, _ = _motion_series(tmp_path)
    outputs = _reduce(tmp_path, skip_vols=1, transforms=str(tmp_path / 'hmc.txt'), **kwargs)

    assert outputs.out_indices == indices
    out = nb.load(outputs.out_file)
    assert out.get_data_dtype() == np.float32
    np.testing.assert_allclose(out.affine, affine)
    assert out.shape == data.shape[:3]


@pytest.mark.parametrize('method', ['mean', 'first'])
def test_ReduceSeries_no_transforms(tmp_path, method):
    """Without transforms, the selected frames are averaged as stored."""
    data, affine, _ = _motion_series(tmp_path)
    outputs = _reduce(tmp_path, skip_vols=1, method=method)

    out = nb.load(outputs.out_file)
    assert out.get_data_dtype() == np.float32
    np.testing.assert_allclose(out.affine, affine)
    assert _codes(out) == _codes(nb.load(tmp_path / 'series.nii.gz')) == (1, 1, 'mm')
    np.testing.assert_allclose(
        out.get_fdata(), data[..., outputs.out_indices].mean(axis=-1), atol=1e-5
    )


@pytest.mark.parametrize(
    ('method', 'indices'),
    [('first', [0]), ('mean', list(range(8))), ('early', [0, 1, 2, 4, 7])],
)
def test_ReduceSeries_fallback(tmp_path, method, indices):
    """If skip_vols leaves no frames, selection starts at the first frame."""
    _motion_series(tmp_path)
    outputs = _reduce(
        tmp_path, skip_vols=N_FRAMES, method=method, transforms=str(tmp_path / 'hmc.txt')
    )
    assert outputs.out_indices == indices


@pytest.mark.parametrize(('trait', 'value'), [('skip_vols', -1), ('n_vols', 0)])
def test_ReduceSeries_rejects_out_of_range(trait, value):
    """Negative skip_vols and an empty window are rejected on assignment."""
    with pytest.raises(TraitError):
        ReduceSeries(**{trait: value})


@pytest.mark.parametrize('method', ['mean', 'first', 'early'])
def test_ReduceSeries_matches_resample_all(tmp_path, method):
    """Resampling only the selected frames equals resampling all and selecting."""
    rng = np.random.default_rng(3)
    data = 1 + rng.random((6, 7, 8, N_FRAMES), dtype='float32')
    _motion_series(tmp_path, data, np.diag([2.0, 2.0, 2.0, 1.0]))
    transforms = str(tmp_path / 'hmc.txt')

    outputs = _reduce(
        tmp_path,
        skip_vols=1,
        method=method,
        transforms=transforms,
        ref_file=str(tmp_path / 'ref.nii.gz'),
    )
    resampled = pe.Node(
        ResampleSeries(
            in_file=str(tmp_path / 'series.nii.gz'),
            ref_file=str(tmp_path / 'ref.nii.gz'),
            transforms=[transforms],
            order=1,
            mode='nearest',
        ),
        name='resample',
        base_dir=tmp_path,
    ).run()
    expected = np.asanyarray(nb.load(resampled.outputs.out_file).dataobj)

    assert not np.allclose(expected[..., 1], data[..., 1], atol=1e-3)
    out = nb.load(outputs.out_file)
    assert _codes(out) == _codes(nb.load(resampled.outputs.out_file))
    assert _codes(out)[:2] == (4, 3)
    np.testing.assert_allclose(
        out.get_fdata(),
        expected[..., outputs.out_indices].mean(axis=-1),
        atol=1e-5,
    )


def test_ReduceSeries_errors(tmp_path):
    """The early method needs transforms, and they must match the frames."""
    _, _, matrices = _motion_series(tmp_path)

    with pytest.raises(ValueError, match='transforms'):
        _reduce(tmp_path, method='early')

    nt.linear.LinearTransformsMapping(matrices[:-1]).to_filename(tmp_path / 'short.txt', fmt='itk')
    with pytest.raises(ValueError, match='head-motion transforms'):
        _reduce(
            tmp_path, transforms=str(tmp_path / 'short.txt'), ref_file=str(tmp_path / 'ref.nii.gz')
        )


def test_ReduceSeries_stored_flipped(tmp_path):
    """A series and reference stored with i reversed reduce like their RAS copies."""
    rng = np.random.default_rng(4)
    shape = (8, 9, 10)
    data = 1 + rng.random((*shape, N_FRAMES), dtype='float32')
    ras = shape_zoom_affine(shape, [2.0, 2.0, 2.0], x_flip=False)
    las = shape_zoom_affine(shape, [2.0, 2.0, 2.0], x_flip=True)

    results = []
    for name, affine, array in (('ras', ras, data), ('las', las, data[::-1])):
        sub = tmp_path / name
        sub.mkdir()
        _motion_series(sub, array, affine)
        outputs = _reduce(
            sub,
            skip_vols=1,
            method='early',
            transforms=str(sub / 'hmc.txt'),
            ref_file=str(sub / 'ref.nii.gz'),
        )
        out = nb.as_closest_canonical(nb.load(outputs.out_file))
        results.append((outputs.out_indices, out.get_fdata()))

    assert results[0][0] == results[1][0] == [1, 2, 4, 7]
    assert not np.allclose(results[0][1], data[..., [1, 2, 4, 7]].mean(-1), atol=1e-3)
    np.testing.assert_allclose(results[1][1], results[0][1], atol=1e-5)


def test_ReduceSeries_single_frame(tmp_path):
    """A 3D image is one frame, resampled like ResampleSeries would."""
    rng = np.random.default_rng(5)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nb.Nifti1Image(1 + rng.random((6, 7, 8), dtype='float32'), affine).to_filename(
        tmp_path / 'volume.nii.gz'
    )
    nb.Nifti1Image(np.zeros((6, 7, 8), dtype='f4'), affine).to_filename(tmp_path / 'ref.nii.gz')
    matrix = np.eye(4)
    matrix[:3, 3] = (0.7, -0.4, 0.3)
    nt.linear.Affine(matrix).to_filename(tmp_path / 'one.txt', fmt='itk')

    outputs = _reduce(
        tmp_path,
        in_file=str(tmp_path / 'volume.nii.gz'),
        transforms=str(tmp_path / 'one.txt'),
        ref_file=str(tmp_path / 'ref.nii.gz'),
        method='early',
    )
    resampled = pe.Node(
        ResampleSeries(
            in_file=str(tmp_path / 'volume.nii.gz'),
            ref_file=str(tmp_path / 'ref.nii.gz'),
            transforms=[str(tmp_path / 'one.txt')],
            order=1,
            mode='nearest',
        ),
        name='resample',
        base_dir=tmp_path,
    ).run()

    assert outputs.out_indices == [0]
    out = nb.load(outputs.out_file)
    assert out.shape == (6, 7, 8)
    np.testing.assert_allclose(
        out.get_fdata(), nb.load(resampled.outputs.out_file).get_fdata(), atol=1e-5
    )


def test_ReduceSeries_early_center(tmp_path):
    """The displacement of early frames is scored about the center of the reference grid."""
    shape = (6, 7, 8)
    affine = shape_zoom_affine(shape, [2.0, 2.0, 2.0])
    ref_affine = affine.copy()
    ref_affine[0, 3] += 300.0
    data = np.random.default_rng(6).random((*shape, N_FRAMES), dtype='float32')
    _motion_series(tmp_path, data, affine, ref_affine=ref_affine)

    # A 0.2 degree rotation about the origin, which is the center of the in_file grid
    matrices = np.tile(np.eye(4), (N_FRAMES, 1, 1))
    angle = np.deg2rad(0.2)
    matrices[1, :2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    nt.linear.LinearTransformsMapping(matrices).to_filename(tmp_path / 'hmc.txt', fmt='itk')

    def expected_rmsd(center):
        diff = matrices[1] - np.eye(4)
        # Mean squared displacement over a ball of radius 80 mm about center
        return np.sqrt(
            np.sum((diff[:3, :3] @ center) ** 2) + np.sum(diff[:3, :3] ** 2) * 80.0**2 / 5
        )

    ref_center = np.array([300.0, 0.0, 0.0])
    assert expected_rmsd(np.zeros(3)) < 0.5 < expected_rmsd(ref_center)

    kwargs = {'method': 'early', 'n_vols': 2, 'transforms': str(tmp_path / 'hmc.txt')}
    assert _reduce(tmp_path, **kwargs).out_indices == [0, 1]
    assert _reduce(tmp_path, ref_file=str(tmp_path / 'ref.nii.gz'), **kwargs).out_indices == [0]


def _grid_image(path, affine, shape=(6, 7, 8, 3)):
    img = nb.Nifti1Image(np.random.default_rng(7).random(shape, dtype='float32'), affine)
    img.to_filename(path)
    return str(path)


def test_CheckFieldmapGrid_invalid_sform(tmp_path, monkeypatch):
    """A MEDIC fieldmap keeps an invalid sform that fMRIPrep replaces in the BOLD series."""
    monkeypatch.chdir(tmp_path)
    shape = (6, 7, 8, 3)
    qform = np.eye(4)
    qform[:3, :3] = euler2mat(0.15, 0.0, 0.1) @ np.diag([3.0, 3.0, 3.5])
    # The sform does not match the voxel sizes, so ValidateImage replaces it with the qform
    sform = qform @ np.diag([1.0, 1.2, 1.0, 1.0])
    raw = nb.Nifti1Image(np.ones(shape, dtype='float32'), None)
    raw.set_qform(qform, 1)
    raw.set_sform(sform, 1)
    raw.to_filename(tmp_path / 'sub-01_echo-1_part-mag_bold.nii.gz')
    bold_file = ValidateImage(in_file=str(tmp_path / 'sub-01_echo-1_part-mag_bold.nii.gz'))
    bold_file = bold_file.run().outputs.out_file
    assert np.allclose(nb.load(bold_file).affine, qform)
    # sdcflows writes the fieldmap with the raw affine as both sform and qform
    fieldmap = _grid_image(tmp_path / 'sub-01_desc-preproc_fieldmap.nii.gz', raw.affine)

    with pytest.raises(ValueError, match='not on the voxel grid') as excinfo:
        CheckFieldmapGrid(fieldmap=fieldmap, bold_file=bold_file).run()
    message = str(excinfo.value)
    assert fieldmap in message
    assert bold_file in message
    assert 'sform of the BOLD series is invalid' in message
    assert 'part-phase' in message


@pytest.mark.parametrize('case', ['identical', 'rounding', 'reoriented'])
def test_CheckFieldmapGrid_same_grid(tmp_path, case):
    """A fieldmap on the voxel grid of the BOLD series is passed through as is."""
    affine = shape_zoom_affine((6, 7, 8), [2.0, 2.0, 2.5])
    bold_file = _grid_image(tmp_path / 'bold.nii.gz', affine)
    fmap_img = nb.load(bold_file)
    if case == 'rounding':
        fmap_img = nb.Nifti1Image(fmap_img.dataobj, affine + 5e-5)
    elif case == 'reoriented':
        # The same grid, stored with the first two axes flipped and swapped
        fmap_img = fmap_img.as_reoriented([[1, -1], [0, -1], [2, 1]])
        assert not np.allclose(fmap_img.affine, affine)
    fieldmap = str(tmp_path / 'fieldmap.nii.gz')
    fmap_img.to_filename(fieldmap)

    result = CheckFieldmapGrid(fieldmap=fieldmap, bold_file=bold_file).run()

    assert result.outputs.out_file == fieldmap


@pytest.mark.parametrize('case', ['shifted', 'shape'])
def test_CheckFieldmapGrid_off_grid(tmp_path, case):
    """A fieldmap off the voxel grid of the BOLD series is an error naming both files."""
    affine = shape_zoom_affine((6, 7, 8), [2.0, 2.0, 2.5])
    bold_file = _grid_image(tmp_path / 'bold.nii.gz', affine)
    fieldmap = tmp_path / 'fieldmap.nii.gz'
    if case == 'shifted':
        shifted = affine.copy()
        shifted[1, 3] += 1e-3
        fieldmap = _grid_image(fieldmap, shifted)
    else:
        fieldmap = _grid_image(fieldmap, affine, shape=(6, 7, 9, 3))

    with pytest.raises(ValueError, match='not on the voxel grid') as excinfo:
        CheckFieldmapGrid(fieldmap=fieldmap, bold_file=bold_file).run()
    message = str(excinfo.value)
    assert fieldmap in message
    assert bold_file in message
    if case == 'shape':
        assert 'another run or resolution' in message
    else:
        assert 'sform of the BOLD series is invalid' in message
