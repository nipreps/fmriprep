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
"""Tests for the T2* map workflow."""

from nipype.interfaces.base import isdefined

from .... import config
from ..t2s import init_bold_t2s_wf


def test_bold_t2s_wf_curvefit(monkeypatch):
    monkeypatch.setattr(config.workflow, 'me_t2s_fit_method', 'curvefit')

    wf = init_bold_t2s_wf(echo_times=[0.015, 0.030, 0.045], mem_gb=1, omp_nthreads=1)
    inputs = wf.get_node('t2smap_node').inputs
    assert inputs.fittype == 'curvefit'
    assert inputs.interpolate_failing_voxels is True
    assert 'the fit was repeated with initial values' in wf.__desc__
    assert 'nearest successfully fit voxel' in wf.__desc__


def test_bold_t2s_wf_loglin(monkeypatch):
    monkeypatch.setattr(config.workflow, 'me_t2s_fit_method', 'loglin')

    wf = init_bold_t2s_wf(echo_times=[0.015, 0.030, 0.045], mem_gb=1, omp_nthreads=1)
    inputs = wf.get_node('t2smap_node').inputs
    assert inputs.fittype == 'loglin'
    assert not isdefined(inputs.interpolate_failing_voxels)
    assert 'nearest successfully fit voxel' not in wf.__desc__
