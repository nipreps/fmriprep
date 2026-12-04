# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""
Calculate BOLD confounds
^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_bold_confound_masks_wf
.. autofunction:: init_bold_confs_wf
.. autofunction:: init_bold_compcor_wf

"""

from nipype.algorithms import confounds as nac
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.interfaces.confounds import (
    FramewiseDisplacement,
    FSLMotionParams,
    FSLRMSDeviation,
)
from templateflow.api import get as get_template

from ...config import DEFAULT_MEMORY_MIN_GB
from ...interfaces import DerivativesDataSink
from ...interfaces.confounds import (
    AFNIMotionParams,
    CosineBasis,
    FilterDropped,
    FMRISummary,
    GatherConfounds,
    RenameACompCor,
)
from ...utils.bids import dismiss_echo


def init_bold_confound_masks_wf(
    mem_gb: float,
    *,
    freesurfer: bool = False,
    name: str = 'bold_confound_masks_wf',
):
    """
    Build a workflow to generate the tissue and crown masks used by the confounds workflows.

    The CSF, WM and combined CSF+WM masks are derived from the anatomical tissue
    probability maps, resampled into BOLD space and binarized.
    The crown mask covers voxels just outside the brain.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmriprep.workflows.bold.confounds import init_bold_confound_masks_wf
            wf = init_bold_confound_masks_wf(mem_gb=1)

    Parameters
    ----------
    mem_gb : :obj:`float`
        Size of BOLD file in GB - please note that this size
        should be calculated after resamplings that may extend
        the FoV
    freesurfer : :obj:`bool`
        Set to ``True`` if the input volume fractions for the tissue
        masks come from FreeSurfer's ``aseg``.
        sMRIPrep always uses FAST for tissue probability maps, so we always set this to False.
    name : :obj:`str`
        Name of workflow (default: ``bold_confound_masks_wf``)

    Inputs
    ------
    bold
        BOLD image, after the prescribed corrections (STC, HMC and SDC)
        when available.
    run_mask
        BOLD series mask
    t1w_mask
        Mask of the skull-stripped template image
    t1w_tpms
        List of tissue probability maps in T1w space
    run2anat_xfm
        Affine matrix that maps the BOLD reference space into alignment with
        the anatomical (T1w) space

    Outputs
    -------
    csf_mask
        Binarized CSF mask in BOLD space
    wm_mask
        Binarized WM mask in BOLD space
    csf_wm_mask
        Binarized combined CSF+WM mask in BOLD space
    crown_mask
        Mask of brain edge voxels

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms
    from niworkflows.interfaces.morphology import BinaryDilation, BinarySubtraction
    from niworkflows.interfaces.nibabel import ApplyMask, Binarize

    from ...interfaces.confounds import aCompCorMasks

    gm_desc = (
        "dilating a GM mask extracted from the FreeSurfer's *aseg* segmentation"
        if freesurfer
        else (
            'thresholding the corresponding partial volume map at 0.05 and then '
            'dilating the mask by 3 voxels'
        )
    )

    workflow = Workflow(name=name)
    workflow.__desc__ = f"""\
For confound estimation, CSF, WM and combined CSF+WM masks were generated in
anatomical space from the corresponding probabilistic maps.
Instead of eroding the masks by 2 pixels on BOLD space [as in @compcor],
a mask of pixels that likely contain a volume fraction of GM was subtracted from them.
This mask was obtained by {gm_desc}, and it ensures that signals are not extracted
from voxels containing a minimal fraction of GM.
Finally, these masks were resampled into BOLD space and binarized by
thresholding at 0.99 (as in the original implementation).
"""
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['bold', 'run_mask', 't1w_mask', 't1w_tpms', 'run2anat_xfm']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['csf_mask', 'wm_mask', 'csf_wm_mask', 'crown_mask']),
        name='outputnode',
    )

    # Project T1w mask into BOLD space and merge with BOLD brainmask
    t1w_mask_tfm = pe.Node(
        ApplyTransforms(interpolation='MultiLabel', invert_transform_flags=[True]),
        name='t1w_mask_tfm',
    )
    union_mask = pe.Node(niu.Function(function=_binary_union), name='union_mask')

    # Create the crown mask
    dilated_mask = pe.Node(BinaryDilation(), name='dilated_mask')
    subtract_mask = pe.Node(BinarySubtraction(), name='subtract_mask')
    crown_clip = pe.Node(
        niu.Function(function=_clip_mask_to_coverage), name='crown_clip', mem_gb=mem_gb
    )

    # Generate tissue probseg maps
    tissue_masks = pe.Node(aCompCorMasks(is_aseg=freesurfer), name='tissue_masks')

    # Resample probseg maps in BOLD space via BOLD-to-T1w transform
    resample_tissue_masks = pe.MapNode(
        ApplyTransforms(interpolation='Gaussian', invert_transform_flags=[True]),
        iterfield=['input_image'],
        name='resample_tissue_masks',
        mem_gb=0.1,
    )
    clip_tissue_masks = pe.MapNode(ApplyMask(), name='clip_tissue_masks', iterfield=['in_file'])
    binarize_tissue_masks = pe.MapNode(
        Binarize(thresh_low=0.99), name='binarize_tissue_masks', iterfield=['in_file']
    )
    # aCompCorMasks returns the masks in the order CSF, WM, CSF+WM
    split_masks = pe.Node(
        niu.Split(splits=[1, 1, 1], squeeze=True),
        name='split_masks',
        run_without_submitting=True,
    )

    workflow.connect([
        # Crown mask
        (inputnode, t1w_mask_tfm, [('t1w_mask', 'input_image'),
                                   ('run_mask', 'reference_image'),
                                   ('run2anat_xfm', 'transforms')]),
        (inputnode, union_mask, [('run_mask', 'mask1')]),
        (t1w_mask_tfm, union_mask, [('output_image', 'mask2')]),
        (union_mask, dilated_mask, [('out', 'in_mask')]),
        (union_mask, subtract_mask, [('out', 'in_subtract')]),
        (dilated_mask, subtract_mask, [('out_mask', 'in_base')]),
        (subtract_mask, crown_clip, [('out_mask', 'mask')]),
        (inputnode, crown_clip, [('bold', 'bold')]),
        (crown_clip, outputnode, [('out', 'crown_mask')]),
        # Tissue masks
        (inputnode, tissue_masks, [('t1w_tpms', 'in_vfs'),
                                   (('bold', _get_zooms), 'bold_zooms')]),
        (inputnode, resample_tissue_masks, [('run2anat_xfm', 'transforms'),
                                            ('run_mask', 'reference_image')]),
        (inputnode, clip_tissue_masks, [('run_mask', 'in_mask')]),
        (tissue_masks, resample_tissue_masks, [('out_masks', 'input_image')]),
        (resample_tissue_masks, clip_tissue_masks, [('output_image', 'in_file')]),
        (clip_tissue_masks, binarize_tissue_masks, [('out_file', 'in_file')]),
        (binarize_tissue_masks, split_masks, [('out_file', 'inlist')]),
        (split_masks, outputnode, [('out1', 'csf_mask'),
                                   ('out2', 'wm_mask'),
                                   ('out3', 'csf_wm_mask')]),
    ])  # fmt:skip

    return workflow


def init_bold_confs_wf(
    mem_gb: float,
    metadata: dict,
    *,
    regressors_dvars_th: float,
    regressors_fd_th: float,
    hmc_method: str = 'mcflirt',
    name: str = 'bold_confs_wf',
):
    """
    Build a workflow to generate and write out confounding signals.

    This workflow calculates confounds for a BOLD series, and aggregates them
    into a :abbr:`TSV (tab-separated value)` file, for use as nuisance
    regressors in a :abbr:`GLM (general linear model)`.
    The following confounds are calculated, with column headings in parentheses:

    #. Region-wise average signal (``csf``, ``white_matter``, ``global_signal``)
    #. DVARS - original and standardized variants (``dvars``, ``std_dvars``)
    #. Framewise displacement, based on head-motion parameters
       (``framewise_displacement``)
    #. Cosine basis set for high-pass filtering w/ 0.008 Hz cut-off
       (``cosine_XX``)
    #. Non-steady-state volumes (``non_steady_state_XX``)
    #. Estimated head-motion parameters, in mm and rad
       (``trans_x``, ``trans_y``, ``trans_z``, ``rot_x``, ``rot_y``, ``rot_z``)

    The cosine basis, as well as one regressor per non-steady-state volume, are included
    for convenience.
    CompCor regressors are computed by :func:`init_bold_compcor_wf` and merged
    with this table in :func:`init_bold_apply_wf`.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmriprep.workflows.bold.confounds import init_bold_confs_wf
            wf = init_bold_confs_wf(
                mem_gb=1,
                metadata={},
                regressors_dvars_th=1.5,
                regressors_fd_th=0.5,
            )

    Parameters
    ----------
    mem_gb : :obj:`float`
        Size of BOLD file in GB - please note that this size
        should be calculated after resamplings that may extend
        the FoV
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    regressors_dvars_th : :obj:`float`
        Criterion for flagging DVARS outliers
    regressors_fd_th : :obj:`float`
        Criterion for flagging framewise displacement outliers
    hmc_method : :obj:`str`
        Head-motion estimator whose parameter convention the motion parameters follow:
        ``'mcflirt'`` (default, FSL's) or ``'3dvolreg'`` (AFNI's, see
        :class:`~fmriprep.interfaces.confounds.AFNIMotionParams`)
    name : :obj:`str`
        Name of workflow (default: ``bold_confs_wf``)

    Inputs
    ------
    bold
        BOLD image, after the prescribed corrections (STC, HMC and SDC)
        when available.
    run_mask
        BOLD series mask
    motion_xfm
        ITK-formatted head motion transforms
    skip_vols
        number of non steady state volumes
    csf_mask, wm_mask, csf_wm_mask
        Binarized CSF, WM and combined masks in BOLD space, from
        :func:`init_bold_confound_masks_wf`

    Outputs
    -------
    confounds_file
        TSV of all aggregated confounds, without CompCor regressors
    confounds_metadata
        Confounds metadata dictionary.

    """
    from nireports.interfaces.nuisance import ConfoundsCorrelationPlot
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.confounds import ExpandModel, SpikeRegressors
    from niworkflows.interfaces.images import SignalExtraction
    from niworkflows.interfaces.utility import AddTSVHeader, DictMerge

    workflow = Workflow(name=name)
    workflow.__desc__ = f"""\
Several confounding time-series were calculated based on the
*preprocessed BOLD*: framewise displacement (FD), DVARS and
three region-wise global signals.
FD was computed using two formulations following Power (absolute sum of
relative motions, @power_fd_dvars) and Jenkinson (relative root mean square
displacement between affines, @mcflirt).
FD and DVARS are calculated for each functional run, both using their
implementations in *Nipype* [following the definitions by @power_fd_dvars].
The three global signals are extracted within the CSF and WM masks described
above and within the whole-brain mask.
The head-motion estimates calculated in the correction step were also
placed within the corresponding confounds file.
The confound time series derived from head motion estimates and global
signals were expanded with the inclusion of temporal derivatives and
quadratic terms for each [@confounds_satterthwaite_2013].
Frames that exceeded a threshold of {regressors_fd_th} mm FD or
{regressors_dvars_th} standardized DVARS were annotated as motion outliers.
"""
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'run_mask',
                'hmc_boldref',
                'motion_xfm',
                'skip_vols',
                'csf_mask',
                'wm_mask',
                'csf_wm_mask',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['confounds_file', 'confounds_metadata']),
        name='outputnode',
    )

    # DVARS
    dvars = pe.Node(
        nac.ComputeDVARS(save_nstd=True, save_std=True, remove_zerovariance=True),
        name='dvars',
        mem_gb=mem_gb,
    )

    # Motion parameters, in the convention of the head-motion estimator
    motion_params = pe.Node(
        AFNIMotionParams() if hmc_method == '3dvolreg' else FSLMotionParams(),
        name='motion_params',
    )

    # Frame displacement
    fdisp = pe.Node(FramewiseDisplacement(), name='fdisp')
    rmsd = pe.Node(FSLRMSDeviation(), name='rmsd')

    signals_class_labels = ['global_signal', 'csf', 'white_matter', 'csf_wm']
    merge_rois = pe.Node(niu.Merge(4), name='merge_rois', run_without_submitting=True)
    signals = pe.Node(
        SignalExtraction(class_labels=signals_class_labels), name='signals', mem_gb=mem_gb
    )

    # Arrange confounds
    add_dvars_header = pe.Node(
        AddTSVHeader(columns=['dvars']),
        name='add_dvars_header',
        mem_gb=0.01,
        run_without_submitting=True,
    )
    add_std_dvars_header = pe.Node(
        AddTSVHeader(columns=['std_dvars']),
        name='add_std_dvars_header',
        mem_gb=0.01,
        run_without_submitting=True,
    )
    concat = pe.Node(GatherConfounds(), name='concat', mem_gb=0.01, run_without_submitting=True)
    cosine_basis = pe.Node(CosineBasis(), name='cosine_basis')
    if 'RepetitionTime' in metadata:
        cosine_basis.inputs.repetition_time = metadata['RepetitionTime']

    # Combine all confounds metadata
    mrg_conf_metadata = pe.Node(
        niu.Merge(2), name='merge_confound_metadata', run_without_submitting=True
    )
    # Tissue mean time series
    mrg_conf_metadata.inputs.in1 = {label: {'Method': 'Mean'} for label in signals_class_labels}

    # Movement parameters
    def _trans(neg, pos):
        return {
            'Description': f'Translation along {neg}-{pos} axis, positive toward {pos}.',
            'Units': 'mm',
            'Method': hmc_method,
        }

    def _rot(axis, name, afni_note):
        note = f' {afni_note}' if hmc_method == '3dvolreg' else ''
        return {
            'Description': f'Rotation about {axis} axis, also known as "{name}".{note}',
            'Units': 'rad',
            'Method': hmc_method,
        }

    mrg_conf_metadata.inputs.in2 = {
        'trans_x': _trans('left', 'right'),
        'trans_y': _trans('posterior', 'anterior'),
        'trans_z': _trans('inferior', 'superior'),
        'rot_x': _rot('left-right', 'pitch', 'Negated from AFNI.'),
        'rot_y': _rot('posterior-anterior', 'roll', 'AFNI reports its negation as "yaw".'),
        'rot_z': _rot('inferior-superior', 'yaw', 'AFNI reports as "roll".'),
        'framewise_displacement': {'Units': 'mm'},
    }
    mrg_conf_metadata2 = pe.Node(
        DictMerge(), name='merge_confound_metadata2', run_without_submitting=True
    )

    # Expand model to include derivatives and quadratics
    model_expand = pe.Node(
        ExpandModel(model_formula='(dd1(rps + wm + csf + gsr))^^2 + others'),
        name='model_expansion',
    )

    # Add spike regressors
    spike_regress = pe.Node(
        SpikeRegressors(fd_thresh=regressors_fd_th, dvars_thresh=regressors_dvars_th),
        name='spike_regressors',
    )

    # Generate reportlet (Confound correlation)
    conf_corr_plot = pe.Node(
        ConfoundsCorrelationPlot(reference_column='global_signal', max_dim=20),
        name='conf_corr_plot',
    )
    ds_report_conf_corr = pe.Node(
        DerivativesDataSink(
            desc='confoundcorr', datatype='figures', dismiss_entities=dismiss_echo()
        ),
        name='ds_report_conf_corr',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    def _select_cols(table):
        import pandas as pd

        return [
            col for col in pd.read_table(table, nrows=2).columns if not col.startswith('std_dvars')
        ]

    workflow.connect([
        # connect inputnode to each non-anatomical confound node
        (inputnode, dvars, [('bold', 'in_file'),
                            ('run_mask', 'in_mask')]),
        (inputnode, motion_params, [('motion_xfm', 'xfm_file'),
                                    ('hmc_boldref', 'boldref_file')]),
        (inputnode, rmsd, [('motion_xfm', 'xfm_file'),
                           ('hmc_boldref', 'boldref_file')]),
        (motion_params, fdisp, [('out_file', 'in_file')]),
        # Global signals extraction (constrained by anatomy)
        (inputnode, signals, [('bold', 'in_file')]),
        (inputnode, merge_rois, [('run_mask', 'in1'),
                                 ('csf_mask', 'in2'),
                                 ('wm_mask', 'in3'),
                                 ('csf_wm_mask', 'in4')]),
        (merge_rois, signals, [('out', 'label_files')]),

        # Collate computed confounds together
        (dvars, add_dvars_header, [('out_nstd', 'in_file')]),
        (dvars, add_std_dvars_header, [('out_std', 'in_file')]),
        (signals, concat, [('out_file', 'signals')]),
        (fdisp, concat, [('out_file', 'fd')]),
        (inputnode, cosine_basis, [('bold', 'in_file'),
                                   ('skip_vols', 'skip_vols')]),
        (cosine_basis, concat, [('out_file', 'cos_basis')]),
        (motion_params, concat, [('out_file', 'motion')]),
        (rmsd, concat, [('out_file', 'rmsd')]),
        (add_dvars_header, concat, [('out_file', 'dvars')]),
        (add_std_dvars_header, concat, [('out_file', 'std_dvars')]),

        # Confounds metadata
        (mrg_conf_metadata, mrg_conf_metadata2, [('out', 'in_dicts')]),

        # Expand the model with derivatives, quadratics, and spikes
        (concat, model_expand, [('confounds_file', 'confounds_file')]),
        (model_expand, spike_regress, [('confounds_file', 'confounds_file')]),

        # Set outputs
        (spike_regress, outputnode, [('confounds_file', 'confounds_file')]),
        (mrg_conf_metadata2, outputnode, [('out_dict', 'confounds_metadata')]),
        (inputnode, conf_corr_plot, [('skip_vols', 'ignore_initial_volumes')]),
        (concat, conf_corr_plot, [('confounds_file', 'confounds_file'),
                                  (('confounds_file', _select_cols), 'columns')]),
        (conf_corr_plot, ds_report_conf_corr, [('out_file', 'in_file')]),
    ])  # fmt: skip

    return workflow


def init_bold_compcor_wf(
    mem_gb: float,
    metadata: dict,
    *,
    regressors_all_comps: bool,
    name: str = 'bold_compcor_wf',
):
    """
    Build a workflow to generate CompCor regressors.

    The following columns are generated:

    #. Temporal CompCor (``t_comp_cor_XX``) and the mean signal in its mask (``tcompcor``)
    #. Anatomical CompCor, combined, CSF and WM masks
       (``a_comp_cor_XX``, ``c_comp_cor_XX``, ``w_comp_cor_XX``)
    #. Crown (edge) CompCor (``edge_comp_XX``)

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmriprep.workflows.bold.confounds import init_bold_compcor_wf
            wf = init_bold_compcor_wf(
                mem_gb=1,
                metadata={},
                regressors_all_comps=False,
            )

    Parameters
    ----------
    mem_gb : :obj:`float`
        Size of BOLD file in GB
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    regressors_all_comps : :obj:`bool`
        Return all CompCor components, instead of the minimal number
        necessary to explain 50 percent of the variance.
    name : :obj:`str`
        Name of workflow (default: ``bold_compcor_wf``)

    Inputs
    ------
    bold
        BOLD image, after the prescribed corrections
    run_mask
        BOLD series mask
    skip_vols
        number of non steady state volumes
    csf_mask, wm_mask, csf_wm_mask, crown_mask
        Binarized CSF, WM, combined and crown masks in BOLD space, from
        :func:`init_bold_confound_masks_wf`

    Outputs
    -------
    confounds_file
        TSV of the CompCor columns and ``tcompcor``
    confounds_metadata
        Metadata of those columns
    tcompcor_mask
        Mask of the high-variance voxels used for tCompCor

    """
    from nireports.interfaces.nuisance import CompCorVariancePlot
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.images import SignalExtraction
    from niworkflows.interfaces.patches import RobustACompCor as ACompCor
    from niworkflows.interfaces.patches import RobustTCompCor as TCompCor
    from niworkflows.interfaces.reportlets.masks import ROIsPlot
    from niworkflows.interfaces.utility import TSV2JSON, DictMerge

    workflow = Workflow(name=name)
    workflow.__desc__ = """\
Additionally, a set of physiological regressors were extracted to
allow for component-based noise correction [*CompCor*, @compcor].
Principal components are estimated after high-pass filtering the
*preprocessed BOLD* time-series (using a discrete cosine filter with
128s cut-off) for the two *CompCor* variants: temporal (tCompCor)
and anatomical (aCompCor).
tCompCor components are then calculated from the top 2% variable
voxels within the brain mask.
For aCompCor, the CSF, WM and combined CSF+WM masks described above are used.
Components are also calculated separately within the WM and CSF masks.
For each CompCor decomposition, the *k* components with the largest singular
values are retained, such that the retained components' time series are
sufficient to explain 50 percent of variance across the nuisance mask (CSF,
WM, combined, or temporal). The remaining components are dropped from
consideration.
Additional nuisance timeseries are calculated by means of principal components
analysis of the signal found within a thin band (*crown*) of voxels around
the edge of the brain, as proposed by [@patriat_improved_2017].
"""
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'run_mask',
                'skip_vols',
                'csf_mask',
                'wm_mask',
                'csf_wm_mask',
                'crown_mask',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['confounds_file', 'confounds_metadata', 'tcompcor_mask']),
        name='outputnode',
    )

    acompcor = pe.Node(
        ACompCor(
            components_file='acompcor.tsv',
            header_prefix='a_comp_cor_',
            pre_filter='cosine',
            save_pre_filter=True,
            save_metadata=True,
            mask_names=['CSF', 'WM', 'combined'],
            merge_method='none',
            failure_mode='NaN',
        ),
        name='acompcor',
        mem_gb=mem_gb,
    )

    crowncompcor = pe.Node(
        ACompCor(
            components_file='crown_compcor.tsv',
            header_prefix='edge_comp_',
            pre_filter='cosine',
            save_pre_filter=True,
            save_metadata=True,
            mask_names=['Edge'],
            merge_method='none',
            failure_mode='NaN',
            num_components=24,
        ),
        name='crowncompcor',
        mem_gb=mem_gb,
    )

    tcompcor = pe.Node(
        TCompCor(
            components_file='tcompcor.tsv',
            header_prefix='t_comp_cor_',
            pre_filter='cosine',
            save_pre_filter=True,
            save_metadata=True,
            percentile_threshold=0.02,
            failure_mode='NaN',
        ),
        name='tcompcor',
        mem_gb=mem_gb,
    )

    # Set number of components
    if regressors_all_comps:
        acompcor.inputs.num_components = 'all'
        tcompcor.inputs.num_components = 'all'
    else:
        acompcor.inputs.variance_threshold = 0.5
        tcompcor.inputs.variance_threshold = 0.5

    # Set TR if present
    if 'RepetitionTime' in metadata:
        tcompcor.inputs.repetition_time = metadata['RepetitionTime']
        acompcor.inputs.repetition_time = metadata['RepetitionTime']
        crowncompcor.inputs.repetition_time = metadata['RepetitionTime']

    # aCompCor masks, in the order of mask_names
    mrg_acompcor_masks = pe.Node(
        niu.Merge(3), name='mrg_acompcor_masks', run_without_submitting=True
    )

    # Split aCompCor results into a_comp_cor, c_comp_cor, w_comp_cor
    rename_acompcor = pe.Node(RenameACompCor(), name='rename_acompcor')

    # Mean signal within the tCompCor mask
    tcc_signal = pe.Node(
        SignalExtraction(class_labels=['tcompcor']), name='tcc_signal', mem_gb=mem_gb
    )

    concat = pe.Node(GatherConfounds(), name='concat', mem_gb=0.01, run_without_submitting=True)

    # CompCor metadata
    tcc_metadata_filter = pe.Node(FilterDropped(), name='tcc_metadata_filter')
    acc_metadata_filter = pe.Node(FilterDropped(), name='acc_metadata_filter')
    tcc_metadata_fmt = pe.Node(
        TSV2JSON(
            index_column='component',
            drop_columns=['mask'],
            output=None,
            additional_metadata={'Method': 'tCompCor'},
            enforce_case=True,
        ),
        name='tcc_metadata_fmt',
    )
    acc_metadata_fmt = pe.Node(
        TSV2JSON(
            index_column='component',
            output=None,
            additional_metadata={'Method': 'aCompCor'},
            enforce_case=True,
        ),
        name='acc_metadata_fmt',
    )
    crowncc_metadata_fmt = pe.Node(
        TSV2JSON(
            index_column='component',
            output=None,
            additional_metadata={'Method': 'EdgeRegressor'},
            enforce_case=True,
        ),
        name='crowncc_metadata_fmt',
    )

    # Combine all confounds metadata
    mrg_conf_metadata = pe.Node(
        niu.Merge(4), name='merge_confound_metadata', run_without_submitting=True
    )
    mrg_conf_metadata.inputs.in4 = {'tcompcor': {'Method': 'Mean'}}
    mrg_conf_metadata2 = pe.Node(
        DictMerge(), name='merge_confound_metadata2', run_without_submitting=True
    )

    # Generate reportlet (ROIs)
    mrg_compcor = pe.Node(
        niu.Merge(3, ravel_inputs=True), name='mrg_compcor', run_without_submitting=True
    )
    rois_plot = pe.Node(
        ROIsPlot(colors=['b', 'magenta', 'g'], generate_report=True),
        name='rois_plot',
        mem_gb=mem_gb,
    )

    ds_report_bold_rois = pe.Node(
        DerivativesDataSink(desc='rois', datatype='figures', dismiss_entities=dismiss_echo()),
        name='ds_report_bold_rois',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    # Generate reportlet (CompCor)
    mrg_cc_metadata = pe.Node(
        niu.Merge(2), name='merge_compcor_metadata', run_without_submitting=True
    )
    compcor_plot = pe.Node(
        CompCorVariancePlot(
            variance_thresholds=(0.5, 0.7, 0.9),
            metadata_sources=['tCompCor', 'aCompCor', 'crownCompCor'],
        ),
        name='compcor_plot',
    )

    ds_report_compcor = pe.Node(
        DerivativesDataSink(
            desc='compcorvar', datatype='figures', dismiss_entities=dismiss_echo()
        ),
        name='ds_report_compcor',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    workflow.connect([
        (inputnode, acompcor, [('bold', 'realigned_file'),
                               ('skip_vols', 'ignore_initial_volumes')]),
        (mrg_acompcor_masks, acompcor, [('out', 'mask_files')]),
        (inputnode, mrg_acompcor_masks, [('csf_mask', 'in1'),
                                         ('wm_mask', 'in2'),
                                         ('csf_wm_mask', 'in3')]),
        (acompcor, rename_acompcor, [('components_file', 'components_file'),
                                     ('metadata_file', 'metadata_file')]),
        (inputnode, crowncompcor, [('bold', 'realigned_file'),
                                   ('skip_vols', 'ignore_initial_volumes'),
                                   ('crown_mask', 'mask_files')]),
        (inputnode, tcompcor, [('bold', 'realigned_file'),
                               ('skip_vols', 'ignore_initial_volumes'),
                               ('run_mask', 'mask_files')]),
        (inputnode, tcc_signal, [('bold', 'in_file')]),
        (tcompcor, tcc_signal, [('high_variance_masks', 'label_files')]),

        # Collate computed regressors
        (tcc_signal, concat, [('out_file', 'signals')]),
        (tcompcor, concat, [('components_file', 'tcompcor')]),
        (rename_acompcor, concat, [('components_file', 'acompcor')]),
        (crowncompcor, concat, [('components_file', 'crowncompcor')]),

        # Confounds metadata
        (tcompcor, tcc_metadata_filter, [('metadata_file', 'in_file')]),
        (tcc_metadata_filter, tcc_metadata_fmt, [('out_file', 'in_file')]),
        (rename_acompcor, acc_metadata_filter, [('metadata_file', 'in_file')]),
        (acc_metadata_filter, acc_metadata_fmt, [('out_file', 'in_file')]),
        (crowncompcor, crowncc_metadata_fmt, [('metadata_file', 'in_file')]),
        (tcc_metadata_fmt, mrg_conf_metadata, [('output', 'in1')]),
        (acc_metadata_fmt, mrg_conf_metadata, [('output', 'in2')]),
        (crowncc_metadata_fmt, mrg_conf_metadata, [('output', 'in3')]),
        (mrg_conf_metadata, mrg_conf_metadata2, [('out', 'in_dicts')]),

        # Set outputs
        (concat, outputnode, [('confounds_file', 'confounds_file')]),
        (mrg_conf_metadata2, outputnode, [('out_dict', 'confounds_metadata')]),
        (tcompcor, outputnode, [('high_variance_masks', 'tcompcor_mask')]),

        # Reportlets
        (inputnode, rois_plot, [('bold', 'in_file'),
                                ('run_mask', 'in_mask')]),
        (tcompcor, mrg_compcor, [('high_variance_masks', 'in1')]),
        (inputnode, mrg_compcor, [('csf_wm_mask', 'in2'),
                                  ('crown_mask', 'in3')]),
        (mrg_compcor, rois_plot, [('out', 'in_rois')]),
        (rois_plot, ds_report_bold_rois, [('out_report', 'in_file')]),
        (tcompcor, mrg_cc_metadata, [('metadata_file', 'in1')]),
        (acompcor, mrg_cc_metadata, [('metadata_file', 'in2')]),
        (crowncompcor, mrg_cc_metadata, [('metadata_file', 'in3')]),
        (mrg_cc_metadata, compcor_plot, [('out', 'metadata_files')]),
        (compcor_plot, ds_report_compcor, [('out_file', 'in_file')]),
    ])  # fmt: skip

    return workflow


def init_carpetplot_wf(
    mem_gb: float, metadata: dict, cifti_output: bool, name: str = 'bold_carpet_wf'
):
    """
    Build a workflow to generate *carpet* plots.

    Resamples the MNI parcellation (ad-hoc parcellation derived from the
    Harvard-Oxford template and others).

    Parameters
    ----------
    mem_gb : :obj:`float`
        Size of BOLD file in GB - please note that this size
        should be calculated after resamplings that may extend
        the FoV
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    name : :obj:`str`
        Name of workflow (default: ``bold_carpet_wf``)

    Inputs
    ------
    bold
        BOLD image, after the prescribed corrections (STC, HMC and SDC)
        when available.
    bold_mask
        BOLD series mask
    confounds_file
        TSV of all aggregated confounds
    run2anat_xfm
        Affine matrix that maps the BOLD reference space into alignment with
        the anatomical (T1w) space
    std2anat_xfm
        ANTs-compatible affine-and-warp transform file
    cifti_bold
        BOLD image in CIFTI format, to be used in place of volumetric BOLD
    crown_mask
        Mask of brain edge voxels
    acompcor_mask
        Mask of deep WM+CSF
    dummy_scans
        Number of nonsteady states to be dropped at the beginning of the timeseries.

    Outputs
    -------
    out_carpetplot
        Path of the generated SVG file

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'confounds_file',
                'run2anat_xfm',
                'std2anat_xfm',
                'cifti_bold',
                'crown_mask',
                'acompcor_mask',
                'dummy_scans',
            ]
        ),
        name='inputnode',
    )

    outputnode = pe.Node(niu.IdentityInterface(fields=['out_carpetplot']), name='outputnode')

    # Carpetplot and confounds plot
    conf_plot = pe.Node(
        FMRISummary(
            tr=metadata['RepetitionTime'],
            confounds_list=[
                ('global_signal', None, 'GS'),
                ('csf', None, 'CSF'),
                ('white_matter', None, 'WM'),
                ('std_dvars', None, 'DVARS'),
                ('framewise_displacement', 'mm', 'FD'),
            ],
        ),
        name='conf_plot',
        mem_gb=mem_gb,
    )
    ds_report_bold_conf = pe.Node(
        DerivativesDataSink(
            desc='carpetplot', datatype='figures', extension='svg', dismiss_entities=dismiss_echo()
        ),
        name='ds_report_bold_conf',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    parcels = pe.Node(niu.Function(function=_carpet_parcellation), name='parcels')
    parcels.inputs.nifti = not cifti_output
    # List transforms
    mrg_xfms = pe.Node(niu.Merge(2), name='mrg_xfms')

    # Warp segmentation into EPI space
    resample_parc = pe.Node(
        ApplyTransforms(
            dimension=3,
            input_image=str(
                get_template(
                    'MNI152NLin2009cAsym',
                    resolution=1,
                    desc='carpet',
                    suffix='dseg',
                    extension=['.nii', '.nii.gz'],
                )
            ),
            invert_transform_flags=[True, False],
            interpolation='MultiLabel',
            args='-u int',
        ),
        name='resample_parc',
    )

    workflow = Workflow(name=name)
    if cifti_output:
        workflow.connect(inputnode, 'cifti_bold', conf_plot, 'in_cifti')

    workflow.connect([
        (inputnode, mrg_xfms, [
            ('run2anat_xfm', 'in1'),
            ('std2anat_xfm', 'in2'),
        ]),
        (inputnode, resample_parc, [('bold_mask', 'reference_image')]),
        (inputnode, parcels, [('crown_mask', 'crown_mask')]),
        (inputnode, parcels, [('acompcor_mask', 'acompcor_mask')]),
        (inputnode, conf_plot, [
            ('bold', 'in_nifti'),
            ('confounds_file', 'confounds_file'),
            ('dummy_scans', 'drop_trs'),
        ]),
        (mrg_xfms, resample_parc, [('out', 'transforms')]),
        (resample_parc, parcels, [('output_image', 'segmentation')]),
        (parcels, conf_plot, [('out', 'in_segm')]),
        (conf_plot, ds_report_bold_conf, [('out_file', 'in_file')]),
        (conf_plot, outputnode, [('out_file', 'out_carpetplot')]),
    ])  # fmt:skip
    return workflow


def _binary_union(mask1, mask2):
    """Generate the union of two masks."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    img = nb.load(mask1)
    mskarr1 = np.asanyarray(img.dataobj, dtype=int) > 0
    mskarr2 = np.asanyarray(nb.load(mask2).dataobj, dtype=int) > 0
    out = img.__class__(mskarr1 | mskarr2, img.affine, img.header)
    out.set_data_dtype('uint8')
    out_name = Path('mask_union.nii.gz').absolute()
    out.to_filename(out_name)
    return str(out_name)


def _clip_mask_to_coverage(mask, bold):
    """Restrict mask to voxels where the BOLD time series carries variance."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    img = nb.load(mask)
    mskarr = np.asanyarray(img.dataobj, dtype=int) > 0
    has_signal = nb.load(bold).get_fdata().var(axis=-1) > 0
    out = img.__class__(mskarr & has_signal, img.affine, img.header)
    out.set_data_dtype('uint8')
    out_name = Path('crown_mask_clipped.nii.gz').absolute()
    out.to_filename(out_name)
    return str(out_name)


def _carpet_parcellation(segmentation, crown_mask, acompcor_mask, nifti=False):
    """Generate the union of two masks."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    img = nb.load(segmentation)

    lut = np.zeros((256,), dtype='uint8')
    lut[100:201] = 1 if nifti else 0  # Ctx GM
    lut[30:99] = 2 if nifti else 0  # dGM
    lut[1:11] = 3 if nifti else 1  # WM+CSF
    lut[255] = 5 if nifti else 0  # Cerebellum
    # Apply lookup table
    seg = lut[np.uint16(img.dataobj)]
    seg[np.bool_(nb.load(crown_mask).dataobj)] = 6 if nifti else 2
    # Separate deep from shallow WM+CSF
    seg[np.bool_(nb.load(acompcor_mask).dataobj)] = 4 if nifti else 1

    outimg = img.__class__(seg.astype('uint8'), img.affine, img.header)
    outimg.set_data_dtype('uint8')
    out_file = Path('segments.nii.gz').absolute()
    outimg.to_filename(out_file)
    return str(out_file)


def _get_zooms(in_file):
    import nibabel as nb

    return tuple(nb.load(in_file).header.get_zooms()[:3])
