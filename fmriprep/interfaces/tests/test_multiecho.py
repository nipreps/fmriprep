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
"""Tests for the T2SMap interface."""

import pytest
from traits.api import TraitError

from ..multiecho import T2SMap


@pytest.fixture
def t2smap(tmp_path):
    in_files = []
    for echo in (1, 2, 3):
        in_file = tmp_path / f'echo-{echo}_bold.nii.gz'
        in_file.touch()
        in_files.append(str(in_file))

    return T2SMap(in_files=in_files, echo_times=[0.013, 0.027, 0.043])


def test_t2smap_echo_times_in_seconds(t2smap):
    """Echo times are passed in seconds, as tedana expects."""
    assert '-e 0.013 0.027 0.043' in t2smap.cmdline


@pytest.mark.parametrize(
    ('n_exclude', 'expected'),
    [
        (None, None),
        (0, None),
        (1, '--exclude 0:1'),
        (4, '--exclude 0:4'),
    ],
)
def test_t2smap_exclude(t2smap, n_exclude, expected):
    """Volumes are only excluded when there are dummy scans."""
    if n_exclude is not None:
        t2smap.inputs.n_exclude = n_exclude

    cmdline = t2smap.cmdline
    if expected is None:
        assert '--exclude' not in cmdline
    else:
        assert expected in cmdline


def test_t2smap_exclude_negative(t2smap):
    with pytest.raises(TraitError):
        t2smap.inputs.n_exclude = -1


def test_t2smap_interpolate_failing_voxels(t2smap):
    assert '--interpolate-failing-voxels' not in t2smap.cmdline

    t2smap.inputs.interpolate_failing_voxels = True
    assert '--interpolate-failing-voxels' in t2smap.cmdline

    t2smap.inputs.interpolate_failing_voxels = False
    assert '--interpolate-failing-voxels' not in t2smap.cmdline
