import pytest

from ....config import DEFAULT_MEMORY_MIN_GB
from ...tests import mock_config
from ..outputs import init_ds_bold_native_wf, init_ds_volumes_wf


def test_ds_bold_native_mem_gb(tmp_path):
    """Native ds_bold inherits mem_gb['filesize'] when provided and falls back otherwise."""
    bold_file = str(tmp_path / 'sub-01_task-rest_bold.nii.gz')
    metadata = [{'RepetitionTime': 2.0, 'EchoTime': 0.02, 'TaskName': 'rest'}]
    mem_gb = {'filesize': 3.63, 'resampled': 14.52, 'largemem': 20.0}

    with mock_config():
        wf = init_ds_bold_native_wf(
            source_file=bold_file,
            bids_root=str(tmp_path),
            output_dir=str(tmp_path / 'out'),
            multiecho=True,
            bold_output=True,
            echo_output=True,
            all_metadata=metadata,
            mem_gb=mem_gb,
        )
        wf_default = init_ds_bold_native_wf(
            source_file=bold_file,
            bids_root=str(tmp_path),
            output_dir=str(tmp_path / 'out'),
            multiecho=False,
            bold_output=True,
            echo_output=False,
            all_metadata=metadata,
        )
        wf_echo_only = init_ds_bold_native_wf(
            source_file=bold_file,
            bids_root=str(tmp_path),
            output_dir=str(tmp_path / 'out'),
            multiecho=True,
            bold_output=False,
            echo_output=True,
            all_metadata=metadata,
            mem_gb=mem_gb,
        )

    ds_bold = wf.get_node('ds_bold')
    assert ds_bold.mem_gb == pytest.approx(mem_gb['filesize'])
    assert not ds_bold.run_without_submitting
    assert wf.get_node('ds_t2star_bold').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)
    assert wf.get_node('ds_bold_echos').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)

    assert wf_default.get_node('ds_bold').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)
    assert wf_echo_only.get_node('ds_bold') is None


@pytest.mark.parametrize('multiecho', [False, True])
def test_ds_volumes_mem_gb(tmp_path, multiecho):
    """Volumetric ds_bold inherits mem_gb['resampled'] when provided and falls back otherwise."""
    bold_file = str(tmp_path / 'sub-01_task-rest_bold.nii.gz')
    metadata = {'RepetitionTime': 2.0, 'TaskName': 'rest'}
    mem_gb = {'filesize': 3.63, 'resampled': 14.52, 'largemem': 20.0}

    with mock_config():
        wf = init_ds_volumes_wf(
            source_file=bold_file,
            bids_root=str(tmp_path),
            output_dir=str(tmp_path / 'out'),
            multiecho=multiecho,
            metadata=metadata,
            mem_gb=mem_gb,
        )
        wf_default = init_ds_volumes_wf(
            source_file=bold_file,
            bids_root=str(tmp_path),
            output_dir=str(tmp_path / 'out'),
            multiecho=multiecho,
            metadata=metadata,
        )

    ds_bold = wf.get_node('ds_bold')
    assert ds_bold.mem_gb == pytest.approx(mem_gb['resampled'])
    assert not ds_bold.run_without_submitting
    assert wf.get_node('ds_ref').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)
    assert wf.get_node('ds_mask').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)
    if multiecho:
        assert wf.get_node('ds_t2star_std').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)

    assert wf_default.get_node('ds_bold').mem_gb == pytest.approx(DEFAULT_MEMORY_MIN_GB)
