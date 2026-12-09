import logging

import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest
from nibabel.volumeutils import shape_zoom_affine
from nipype.pipeline import engine as pe

from fmriprep.interfaces.resampling import (
    ReconstructFieldmap,
    ReconstructGradient,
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
