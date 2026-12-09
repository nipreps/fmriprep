"""Interfaces for resampling images in a single shot"""

import nibabel as nb
import nitransforms as nt
import nitransforms.resampling
import numpy as np
from nibabel.arrayproxy import reshape_dataobj
from nipost import load_transforms, reconstruct_fieldmap, resample_image
from nipost.epi import get_trt
from nipost.fieldmap import reconstruct_gradient
from nipype import logging
from nipype.interfaces.base import (
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from nipype.utils.filemanip import fname_presuffix

LOGGER = logging.getLogger('nipype.interface')


class ResampleSeriesInputSpec(TraitedSpec):
    in_file = File(exists=True, mandatory=True, desc='3D or 4D image file to resample')
    ref_file = File(exists=True, mandatory=True, desc='File to resample in_file to')
    transforms = InputMultiObject(
        File(exists=True),
        desc='Transform files, from in_file to ref_file (image mode)',
    )
    inverse = InputMultiObject(
        traits.Bool,
        value=[False],
        usedefault=True,
        desc='Whether to invert each file in transforms',
    )
    fieldmap = File(
        exists=True,
        desc='Fieldmap (Hz), in the space given by fieldmap_space',
    )
    fieldmap_space = traits.Enum(
        'target',
        'source',
        usedefault=True,
        desc="Space of fieldmap: 'target', a 3D field in the space of ref_file, applied to "
        "every volume of in_file; or 'source', a field on the grid of in_file, in the "
        'undistorted space of each volume before head-motion correction, with one volume per '
        'volume of in_file (a 3D source-space field applies to a 3D in_file).',
    )
    ro_time = traits.Float(desc='EPI readout time (s).')
    pe_dir = traits.Enum(
        'i',
        'i-',
        'j',
        'j-',
        'k',
        'k-',
        desc='the phase-encoding direction corresponding to in_data',
    )
    fieldmap_gradient = traits.Either(
        File(exists=True),
        'estimate',
        requires=['fieldmap'],
        desc='Fieldmap gradient (Hz/mm) in the space of fieldmap. '
        'For a target-space fieldmap, this should be sampled into the reference space; '
        'for a source-space fieldmap (3D or 4D), use the string "estimate" to estimate '
        'the gradient using central differences. '
        'If provided, intensities are modulated by the Jacobian of the distortion.',
    )
    num_threads = traits.Int(1, usedefault=True, desc='Number of threads to use for resampling')
    output_data_type = traits.Str('float32', usedefault=True, desc='Data type of output image')
    order = traits.Int(3, usedefault=True, desc='Order of interpolation (0=nearest, 3=cubic)')
    mode = traits.Enum(
        'grid-constant',
        'nearest',
        'constant',
        'mirror',
        'reflect',
        'wrap',
        'grid-mirror',
        'grid-wrap',
        usedefault=True,
        desc='How data is extended beyond its boundaries. '
        'See scipy.ndimage.map_coordinates for more details.',
    )
    cval = traits.Float(0.0, usedefault=True, desc='Value to fill past edges of data')
    prefilter = traits.Bool(True, usedefault=True, desc='Spline-prefilter data if order > 1')


class ResampleSeriesOutputSpec(TraitedSpec):
    out_file = File(desc='Resampled image or series')


class ResampleSeries(SimpleInterface):
    """Resample a time series, applying susceptibility and motion correction
    simultaneously.
    """

    input_spec = ResampleSeriesInputSpec
    output_spec = ResampleSeriesOutputSpec

    def _run_interface(self, runtime):
        out_path = fname_presuffix(self.inputs.in_file, suffix='resampled', newpath=runtime.cwd)

        source = nb.load(self.inputs.in_file)
        target = nb.load(self.inputs.ref_file)
        if self.inputs.fieldmap:
            fieldmap = nb.load(self.inputs.fieldmap)
            match self.inputs.fieldmap_gradient:
                case 'estimate':
                    fieldmap_gradient = 'estimate'
                case str():
                    fieldmap_gradient = nb.load(self.inputs.fieldmap_gradient)
                case _:
                    fieldmap_gradient = None

            fieldmap_space = self.inputs.fieldmap_space
            if fieldmap_space == 'source' and fieldmap.ndim == 3:
                # One field for one volume
                fieldmap = nb.Nifti1Image(
                    fieldmap.get_fdata(dtype='f4')[..., np.newaxis], fieldmap.affine
                )
        else:
            fieldmap, fieldmap_gradient, fieldmap_space = None, None, 'target'

        nvols = source.shape[3] if source.ndim > 3 else 1

        # No transforms appear Undefined, pass as empty list
        transforms = load_transforms(self.inputs.transforms or [], self.inputs.inverse)

        pe_dir = self.inputs.pe_dir
        ro_time = self.inputs.ro_time
        pe_info = None

        if pe_dir and ro_time:
            pe_axis = 'ijk'.index(pe_dir[0])
            pe_flip = pe_dir.endswith('-')
            pe_info = [(pe_axis, -ro_time if pe_flip else ro_time)] * nvols

        resampled = resample_image(
            source=source,
            target=target,
            transforms=transforms,
            fieldmap=fieldmap,
            pe_info=pe_info,
            fieldmap_gradient=fieldmap_gradient,
            fieldmap_space=fieldmap_space,
            nthreads=self.inputs.num_threads,
            output_dtype=self.inputs.output_data_type,
            order=self.inputs.order,
            mode=self.inputs.mode,
            cval=self.inputs.cval,
            prefilter=self.inputs.prefilter,
        )
        resampled.to_filename(out_path)

        self._results['out_file'] = out_path
        return runtime


class ReduceSeriesInputSpec(TraitedSpec):
    in_file = File(exists=True, mandatory=True, desc='3D or 4D image, frames on the BOLD grid')
    ref_file = File(
        exists=True,
        requires=['transforms'],
        desc='Grid to move the selected frames onto, with their head-motion transforms',
    )
    transforms = File(
        exists=True,
        desc='Head-motion transforms, one per frame of in_file (in_file to ref_file)',
    )
    method = traits.Enum(
        'mean',
        'first',
        'early',
        usedefault=True,
        desc="Frames to average: 'mean' of all after skip_vols; 'first' after skip_vols; "
        "'early' frames of a window of n_vols that stay within max_rmsd of the window's "
        'first frame (requires transforms).',
    )
    skip_vols = traits.Range(
        low=0,
        value=0,
        usedefault=True,
        desc='Leading frames to skip; ignored if it would leave no frames',
    )
    n_vols = traits.Range(
        low=1, value=30, usedefault=True, desc="Length of the window for 'early'"
    )
    max_rmsd = traits.Float(
        0.5,
        usedefault=True,
        desc="Largest RMS displacement (mm) from the window's first frame kept by 'early'",
    )
    num_threads = traits.Int(1, usedefault=True, desc='Number of threads to use for resampling')


class ReduceSeriesOutputSpec(TraitedSpec):
    out_file = File(desc='3D (float32) average of the selected frames')
    out_indices = traits.List(traits.Int, desc="Frames averaged, in in_file's numbering")


class ReduceSeries(SimpleInterface):
    """Average selected frames of a series, optionally in a reference space.

    With ``ref_file`` (and ``transforms``), only the selected frames are moved onto it
    with their head-motion transforms, as :class:`ResampleSeries` would
    (``order=1``, ``mode='nearest'``, no fieldmap), before averaging.
    Otherwise they are averaged as stored; ``transforms`` then only score the
    ``'early'`` frames.
    A 3D ``in_file`` is a single frame, with index 0.
    """

    input_spec = ReduceSeriesInputSpec
    output_spec = ReduceSeriesOutputSpec

    def _run_interface(self, runtime):
        method = self.inputs.method
        in_file = self.inputs.in_file
        img = nb.load(in_file)
        n_frames = img.shape[3] if img.ndim > 3 else 1

        target = nb.load(self.inputs.ref_file) if self.inputs.ref_file else None
        matrices = None
        if self.inputs.transforms:
            matrices = load_transforms([self.inputs.transforms], [False]).matrix
            if matrices.ndim == 2:
                matrices = matrices[np.newaxis]
            if matrices.shape[0] != n_frames:
                raise ValueError(
                    f'{matrices.shape[0]} head-motion transforms for {n_frames} volumes '
                    f'in {in_file}'
                )
        elif method == 'early':
            raise ValueError("method='early' requires head-motion transforms")

        start = self.inputs.skip_vols
        start = start if start < n_frames else 0
        match method:
            case 'first':
                indices = [start]
            case 'mean':
                indices = list(range(start, n_frames))
            case 'early':
                stop = min(start + self.inputs.n_vols, n_frames)
                # Displacement of each frame of the window from its first, in RAS+ mm,
                # over a sphere of 80 mm radius at the center of the reference grid, or of
                # in_file's if there is none (as FSL's rmsdiff)
                grid = img if target is None else target
                diff = matrices[start:stop] @ np.linalg.inv(matrices[start]) - np.eye(4)
                center = grid.affine @ np.append(0.5 * (np.array(grid.shape[:3]) - 1), 1)
                rot = diff[:, :3, :3]
                trans = diff[:, :3, 3] + rot @ center[:3]
                radius = 80.0
                rmsd = np.sqrt(
                    np.sum(trans**2, axis=1)
                    + np.trace(rot.transpose(0, 2, 1) @ rot, axis1=1, axis2=2) * radius**2 / 5
                )
                indices = [start + int(i) for i in np.flatnonzero(rmsd <= self.inputs.max_rmsd)]
                LOGGER.info(
                    f'Averaged {len(indices)} of {stop - start} frames from volume {start} '
                    f'(RMS displacement from volume {start} at most {self.inputs.max_rmsd} mm)'
                )

        # Ensure 4D without loading data
        data = reshape_dataobj(img.dataobj, (*img.shape, 1)[:4])
        # Slice to load first N volumes, then select by indices.
        data = data[..., : indices[-1] + 1][..., indices]

        template = img
        if target is not None:
            resampled = resample_image(
                source=nb.Nifti1Image(data, img.affine),
                target=target,
                transforms=nt.linear.LinearTransformsMapping(matrices[indices]),
                fieldmap=None,
                pe_info=None,
                nthreads=self.inputs.num_threads,
                output_dtype='float32',
                order=1,
                mode='nearest',
                cval=0.0,
                prefilter=True,
            )
            data = np.asanyarray(resampled.dataobj, dtype='float32')
            template = target

        out_img = template.__class__(
            data.mean(axis=-1), template.affine, template.header, dtype='float32'
        )
        out_file = fname_presuffix(in_file, suffix='_reduced', newpath=runtime.cwd)
        out_img.to_filename(out_file)

        self._results['out_file'] = out_file
        self._results['out_indices'] = indices
        return runtime


class CheckFieldmapGridInputSpec(TraitedSpec):
    fieldmap = File(exists=True, mandatory=True, desc='Fieldmap on the voxel grid of bold_file')
    bold_file = File(exists=True, mandatory=True, desc='BOLD series the fieldmap corrects')


class CheckFieldmapGridOutputSpec(TraitedSpec):
    out_file = File(desc='The fieldmap, unchanged')


class CheckFieldmapGrid(SimpleInterface):
    """Check that a source-space fieldmap is on the voxel grid of its BOLD series.

    The check is the one :func:`nipost.resample_image` applies to a fieldmap with
    ``fieldmap_space='source'``: after reorienting the fieldmap to the orientation of
    ``bold_file``, its spatial shape must match and its affine must agree within 1e-4.
    Consumers that use the fieldmap without that check (such as :class:`ReduceSeries`)
    would otherwise give wrong results without an error.

    Raises
    ------
    ValueError
        If the fieldmap is not on the voxel grid of ``bold_file``.
    """

    input_spec = CheckFieldmapGridInputSpec
    output_spec = CheckFieldmapGridOutputSpec

    def _run_interface(self, runtime):
        fieldmap, bold_file = self.inputs.fieldmap, self.inputs.bold_file
        fmap, bold = nb.load(fieldmap), nb.load(bold_file)
        # The reorientation nipost applies, from the header alone
        ornt = nb.orientations.ornt_transform(
            nb.io_orientation(fmap.affine), nb.io_orientation(bold.affine)
        )
        affine = fmap.affine @ nb.orientations.inv_ornt_aff(ornt, fmap.shape[:3])
        shape = tuple(np.array(fmap.shape[:3])[np.argsort(ornt[:, 0])])

        if shape != bold.shape[:3] or not np.allclose(affine, bold.affine, atol=1e-4):
            message = (
                f'The MEDIC fieldmap <{fieldmap}> is not on the voxel grid of the BOLD series '
                f'<{bold_file}> it corrects (shape {shape} vs. {bold.shape[:3]}; largest '
                f'affine difference {np.abs(affine - bold.affine).max():.3g}). '
            )
            if shape != bold.shape[:3]:
                message += (
                    'This usually happens when a precomputed MEDIC fieldmap comes from another '
                    'run or resolution. Delete the precomputed fieldmap for this run, or '
                    'replace it with one estimated from this run, and run fMRIPrep again.'
                )
            else:
                message += (
                    'This usually happens when the sform of the BOLD series is invalid: '
                    'fMRIPrep replaces it when reading the BOLD series, but the fieldmap was '
                    'estimated from the original headers. Repair the headers of the part-mag '
                    'and part-phase NIfTI files of this run so that their sform and qform are '
                    'valid and agree, delete any precomputed MEDIC fieldmap for this run, and '
                    'run fMRIPrep again.'
                )
            raise ValueError(message)

        self._results['out_file'] = fieldmap
        return runtime


class ReconstructFieldmapInputSpec(TraitedSpec):
    in_coeffs = InputMultiObject(
        File(exists=True), mandatory=True, desc='SDCflows-style spline coefficient files'
    )
    target_ref_file = File(
        exists=True, mandatory=True, desc='Image to reconstruct the field in alignment with'
    )
    transforms = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Transform files, from in_file to ref_file (image mode)',
    )
    inverse = InputMultiObject(
        traits.Bool,
        value=[False],
        usedefault=True,
        desc='Whether to invert each file in transforms',
    )


class ReconstructFieldmapOutputSpec(TraitedSpec):
    out_file = File(desc='Fieldmap reconstructed in target_ref_file space')


class ReconstructFieldmap(SimpleInterface):
    """Reconstruct a fieldmap from B-spline coefficients in a target space.

    The field is evaluated directly at the voxels of the target reference,
    mapped into the coefficients' space by the transforms. It is zero beyond
    the support of the coefficients.
    """

    input_spec = ReconstructFieldmapInputSpec
    output_spec = ReconstructFieldmapOutputSpec

    def _run_interface(self, runtime):
        out_path = fname_presuffix(self.inputs.in_coeffs[-1], suffix='rec', newpath=runtime.cwd)

        coefficients = [nb.load(coeff_file) for coeff_file in self.inputs.in_coeffs]
        target = nb.load(self.inputs.target_ref_file)

        transforms = load_transforms(self.inputs.transforms, self.inputs.inverse)

        fieldmap = reconstruct_fieldmap(
            coefficients=coefficients,
            target=target,
            transforms=transforms,
        )
        fieldmap.to_filename(out_path)

        self._results['out_file'] = out_path
        return runtime


class ReconstructGradientInputSpec(ReconstructFieldmapInputSpec):
    # If we need to accommodate fmap2epi transforms, add another field and set `xor`
    # Currently, we always have run2fmap, so no need to duplicate.
    epi2fmap_xfm = File(
        exists=True,
        mandatory=True,
        desc='Affine mapping EPI reference images into the fieldmap space. '
        'Used to map the fieldmap gradient into EPI.'
        'Note that this transform is not inverted based on the `inverse` input.',
    )


class ReconstructGradientOutputSpec(TraitedSpec):
    out_file = File(desc='Fieldmap gradient (Hz/mm) in target_ref_file space')


class ReconstructGradient(SimpleInterface):
    """Evaluate the analytic gradient of a B-spline fieldmap in a target space.

    The gradient is taken along the world axes of the BOLD reference, so that
    :class:`ResampleSeries` can use it to modulate intensities by the Jacobian
    of the distortion.
    """

    input_spec = ReconstructGradientInputSpec
    output_spec = ReconstructGradientOutputSpec

    def _run_interface(self, runtime):
        out_path = fname_presuffix(self.inputs.in_coeffs[-1], suffix='grad', newpath=runtime.cwd)

        coefficients = [nb.load(coeff_file) for coeff_file in self.inputs.in_coeffs]
        target = nb.load(self.inputs.target_ref_file)

        transforms = load_transforms(self.inputs.transforms, self.inputs.inverse)
        fmap2epi = load_transforms([self.inputs.epi2fmap_xfm], [True])

        gradient = reconstruct_gradient(
            coefficients=coefficients,
            target=target,
            fmap2target=transforms,
            fmap2epi=fmap2epi,
        )
        gradient.to_filename(out_path)

        self._results['out_file'] = out_path
        return runtime


class DistortionParametersInputSpec(TraitedSpec):
    in_file = File(exists=True, desc='EPI image corresponding to the metadata')
    metadata = traits.Dict(mandatory=True, desc='metadata corresponding to the inputs')
    fallback = traits.Either(
        None,
        'estimated',
        traits.Float,
        usedefault=True,
        desc='Fallback value for missing metadata',
    )


class DistortionParametersOutputSpec(TraitedSpec):
    readout_time = traits.Float
    pe_direction = traits.Enum('i', 'i-', 'j', 'j-', 'k', 'k-')


class DistortionParameters(SimpleInterface):
    """Retrieve PhaseEncodingDirection and TotalReadoutTime from available metadata.

    One or both parameters may be missing; downstream interfaces should be prepared
    to handle this.
    """

    input_spec = DistortionParametersInputSpec
    output_spec = DistortionParametersOutputSpec

    def _run_interface(self, runtime):
        try:
            self._results['readout_time'] = get_trt(
                self.inputs.metadata,
                self.inputs.in_file or None,
                use_estimate=self.inputs.fallback == 'estimated',
                fallback=self.inputs.fallback if isinstance(self.inputs.fallback, float) else None,
            )
            self._results['pe_direction'] = self.inputs.metadata['PhaseEncodingDirection']
        except (KeyError, ValueError):
            pass

        return runtime


class UpsampleToZoomsInputSpec(TraitedSpec):
    in_files = InputMultiObject(File(exists=True), mandatory=True, desc='images to upsample')
    target_zooms = traits.Tuple(
        (traits.Float, traits.Float, traits.Float),
        mandatory=True,
        desc='the resolution to regrid to',
    )
    tolerance = traits.Float(
        1e-3,
        usedefault=True,
        desc='voxel sizes within this distance of the target are considered equal',
    )


class UpsampleToZoomsOutputSpec(TraitedSpec):
    out_files = traits.List(File(exists=True), desc='upsampled images')


class UpsampleToZooms(SimpleInterface):
    """Regrid images up to ``target_zooms``, avoiding downsampling.

    Axes already finer than requested are held at their acquired resolution, so no
    axis is ever coarsened. Images are regridded as a group, keeping one voxel size
    across the outputs.
    """

    input_spec = UpsampleToZoomsInputSpec
    output_spec = UpsampleToZoomsOutputSpec

    def _run_interface(self, runtime):
        from niworkflows.utils.images import resample_by_spacing

        zooms = np.array([nb.load(f).header.get_zooms()[:3] for f in self.inputs.in_files])
        # Hold any axis already finer than requested at its acquired resolution
        target_zooms = np.minimum(self.inputs.target_zooms, zooms.min(axis=0))

        if not np.any(zooms > target_zooms + self.inputs.tolerance):
            acquired = tuple(zooms.min(axis=0).astype(float).round(3).tolist())
            LOGGER.warning(
                f'Skipping upsampling to {self.inputs.target_zooms}mm: '
                f'images were acquired at {acquired}mm.'
            )
            self._results['out_files'] = list(self.inputs.in_files)
            return runtime

        out_files = []
        for in_file in self.inputs.in_files:
            out_file = fname_presuffix(in_file, suffix='_upsampled', newpath=runtime.cwd)
            resample_by_spacing(in_file, tuple(target_zooms)).to_filename(out_file)
            out_files.append(out_file)

        self._results['out_files'] = out_files
        return runtime


class ResampleTemplateInputSpec(TraitedSpec):
    in_files = InputMultiObject(File(exists=True), mandatory=True, desc='images to average')
    transforms = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='transform files, one per image, from each image to reference',
    )
    reference = File(exists=True, mandatory=True, desc='image defining the output grid')
    intensity_scales = InputMultiObject(
        File(exists=True),
        desc='text files with a factor to scale each image by, as written by '
        '``mri_robust_template --iscaleout``',
    )
    indices = traits.List(
        traits.Bool, desc='boolean mask used to select images to be resampled (default: all)'
    )
    order = traits.Int(3, usedefault=True, desc='order of interpolation (0=nearest, 3=cubic)')


class ResampleTemplateOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='voxelwise median of the resampled images')


class ResampleTemplate(SimpleInterface):
    """Resample images into a reference grid in a single step.

    Each image is resampled directly from its original grid, and optionally scaled
    in intensity, before the voxelwise median template is computed.
    """

    input_spec = ResampleTemplateInputSpec
    output_spec = ResampleTemplateOutputSpec

    def _run_interface(self, runtime):
        n_files = len(self.inputs.in_files)
        scale_files = self.inputs.intensity_scales or []
        mask = self.inputs.indices or [True] * n_files
        if (
            len(self.inputs.transforms) != n_files
            or len(scale_files) not in (0, n_files)
            or len(mask) != n_files
        ):
            raise ValueError(
                'Expected one transform, and optionally one scale and one index, per image.'
            )
        if not any(mask):
            raise ValueError('At least one image must be resampled.')

        scales = [float(np.loadtxt(scale_file)) for scale_file in scale_files] or [1.0] * n_files
        reference = nb.load(self.inputs.reference)

        selected = np.flatnonzero(mask)
        resampled = []
        for i in selected:
            xfm = load_transforms([self.inputs.transforms[i]], [False])
            img = nt.resampling.apply(
                xfm,
                self.inputs.in_files[i],
                reference=reference,
                order=self.inputs.order,
                mode='grid-constant',
                output_dtype='float32',
            )
            resampled.append(np.asanyarray(img.dataobj) * scales[i])

        median = nb.Nifti1Image(
            np.median(resampled, axis=0), reference.affine, reference.header, dtype='float32'
        )

        out_file = fname_presuffix(
            self.inputs.in_files[selected[0]], suffix='_median', newpath=runtime.cwd
        )
        median.to_filename(out_file)
        self._results['out_file'] = out_file
        return runtime
