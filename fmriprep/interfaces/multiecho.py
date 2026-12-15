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
Multi-echo EPI
~~~~~~~~~~~~~~

For using multi-echo EPI data.

"""

import os

from nipype import logging
from nipype.interfaces.base import (
    CommandLine,
    CommandLineInputSpec,
    File,
    TraitedSpec,
    traits,
)

LOGGER = logging.getLogger('nipype.interface')


class T2SMapInputSpec(CommandLineInputSpec):
    in_files = traits.List(
        File(exists=True),
        argstr='-d %s',
        position=1,
        mandatory=True,
        minlen=3,
        desc='multi-echo BOLD EPIs',
    )
    echo_times = traits.List(
        traits.Float,
        argstr='-e %s',
        position=2,
        mandatory=True,
        minlen=3,
        desc='echo times, in seconds',
    )
    mask_file = File(argstr='--mask %s', position=3, desc='mask file', exists=True)
    fittype = traits.Enum(
        'curvefit',
        'loglin',
        argstr='--fittype %s',
        position=4,
        usedefault=True,
        desc=(
            'Desired fitting method: '
            '"loglin" means that a linear model is fit to the log of the data. '
            '"curvefit" means that a more computationally demanding '
            'monoexponential model is fit to the raw data.'
        ),
    )
    n_exclude = traits.Range(
        low=0,
        argstr='--exclude 0:%d',
        position=5,
        desc=(
            'Number of volumes from the beginning of the run to exclude from T2*/S0 estimation. '
            'If 0, no volumes are excluded and ``--exclude`` is not passed to t2smap.'
        ),
    )
    interpolate_failing_voxels = traits.Bool(
        argstr='--interpolate-failing-voxels',
        desc=(
            'Refit voxels where the curvefit fit failed, using the T2*/S0 of the nearest '
            'successfully fit voxel as initial values, and assign voxels that fail again '
            'the T2*/S0 of that nearest successfully fit voxel. Only used with curvefit.'
        ),
    )


class T2SMapOutputSpec(TraitedSpec):
    t2star_map = File(exists=True, desc='limited T2* map')
    s0_map = File(exists=True, desc='limited S0 map')
    optimal_comb = File(exists=True, desc='optimally combined ME-EPI time series')


class T2SMap(CommandLine):
    """
    Runs the tedana T2* workflow to generate an adaptive T2* map and create
    an optimally combined ME-EPI time series.

    Example
    =======

    >>> from fmriprep.interfaces import multiecho
    >>> t2smap = multiecho.T2SMap()
    >>> t2smap.inputs.in_files = ['sub-01_run-01_echo-1_bold.nii.gz',
    ...                           'sub-01_run-01_echo-2_bold.nii.gz',
    ...                           'sub-01_run-01_echo-3_bold.nii.gz']
    >>> t2smap.inputs.echo_times = [0.013, 0.027, 0.043]
    >>> t2smap.cmdline  # doctest: +ELLIPSIS
    't2smap -d sub-01_run-01_echo-1_bold.nii.gz sub-01_run-01_echo-2_bold.nii.gz \
sub-01_run-01_echo-3_bold.nii.gz -e 0.013 0.027 0.043 --fittype curvefit'

    Without dummy scans, no volumes are excluded.

    >>> t2smap.inputs.n_exclude = 0
    >>> t2smap.cmdline  # doctest: +ELLIPSIS
    't2smap -d ... -e 0.013 0.027 0.043 --fittype curvefit'
    >>> t2smap.inputs.n_exclude = 3
    >>> t2smap.inputs.interpolate_failing_voxels = True
    >>> t2smap.cmdline  # doctest: +ELLIPSIS
    't2smap -d ... -e 0.013 0.027 0.043 --fittype curvefit --exclude 0:3 \
--interpolate-failing-voxels'

    ``interpolate_failing_voxels`` has no impact on loglin,
    so it is not passed to t2smap in that case.

    >>> t2smap.inputs.fittype = 'loglin'
    >>> t2smap.cmdline  # doctest: +ELLIPSIS
    't2smap -d ... -e 0.013 0.027 0.043 --fittype loglin --exclude 0:3'
    """

    _cmd = 't2smap'
    input_spec = T2SMapInputSpec
    output_spec = T2SMapOutputSpec

    def _format_arg(self, name, trait_spec, value):
        if name == 'n_exclude' and value == 0:
            # t2smap rejects the empty range "0:0"; with no dummy scans, exclude nothing
            return None
        if name == 'interpolate_failing_voxels' and self.inputs.fittype != 'curvefit':
            # --interpolate-failing-voxels has no impact on loglin, but tedana warns
            return None
        return super()._format_arg(name, trait_spec, value)

    def _list_outputs(self):
        outputs = self._outputs().get()
        out_dir = os.getcwd()
        outputs['t2star_map'] = os.path.join(out_dir, 'T2starmap.nii.gz')
        outputs['s0_map'] = os.path.join(out_dir, 'S0map.nii.gz')
        outputs['optimal_comb'] = os.path.join(out_dir, 'desc-optcom_bold.nii.gz')
        return outputs
