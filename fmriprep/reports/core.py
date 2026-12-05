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
from pathlib import Path

from nireports.assembler.report import Report

from .. import config, data


def run_reports(
    output_dir,
    subject_label,
    run_uuid,
    bootstrap_file=None,
    out_filename='report.html',
    reportlets_dir=None,
    errorname='report.err',
    **entities,
):
    """
    Run the reports.
    """
    robj = Report(
        output_dir,
        run_uuid,
        bootstrap_file=bootstrap_file,
        out_filename=out_filename,
        reportlets_dir=reportlets_dir,
        plugins=None,
        plugin_meta=None,
        metadata=None,
        **entities,
    )

    # Count nbr of subject for which report generation failed
    try:
        robj.generate_report()
    except Exception:  # noqa: BLE001
        import traceback

        log_dir = Path(output_dir) / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / errorname, 'w') as f:
            traceback.print_exc(file=f)
        return subject_label

    return None


def generate_reports(
    subject_list: list[str] | str,
    output_dir: Path | str,
    run_uuid: str,
    session_list: list[str] | str | None = None,
    bootstrap_file: Path | str | None = None,
    work_dir: Path | str | None = None,
    sessionwise: bool = False,
):
    """Generate reports for a list of subjects."""
    reportlets_dir = None
    if work_dir is not None:
        reportlets_dir = Path(work_dir) / 'reportlets'

    if isinstance(subject_list, str):
        subject_list = [subject_list]
    if isinstance(session_list, str):
        session_list = [session_list]

    errors = []
    for subject_label in subject_list:
        subject_label = subject_label.removeprefix('sub-')
        # The number of sessions is intentionally not based on session_list but
        # on the total number of sessions, because I want the final derivatives
        # folder to be the same whether sessions were run one at a time or all-together.
        n_ses = len(config.execution.layout.get_sessions(subject=subject_label))

        if bootstrap_file is not None:
            report_spec = bootstrap_file
            html_report = 'report.html'
        elif n_ses <= config.execution.aggr_ses_reports:
            # If there are only a few session for this subject,
            # we aggregate them in a single visual report.
            report_spec = data.load('reports-spec.yml')
            html_report = 'report.html'
        else:
            # Beyond a threshold, we separate the anatomical report from the functional.
            report_spec = data.load('reports-spec-anat.yml')
            html_report = f'sub-{subject_label}_anat.html'

        if not sessionwise:
            report_error = run_reports(
                output_dir,
                subject_label,
                run_uuid,
                bootstrap_file=report_spec,
                out_filename=html_report,
                reportlets_dir=reportlets_dir,
                errorname=f'report-{run_uuid}-{subject_label}.err',
                subject=subject_label,
            )
            # If the report generation failed, append the subject label for which it failed
            if report_error is not None:
                errors.append(report_error)

        if (n_ses > config.execution.aggr_ses_reports) or sessionwise:
            # Beyond a certain number of sessions per subject,
            # we separate the functional reports per session
            subject_sessions = session_list
            if subject_sessions is None:
                all_filters = config.execution.bids_filters or {}
                filters = all_filters.get('bold', {})
                subject_sessions = config.execution.layout.get_sessions(
                    subject=subject_label, **filters
                )

            for session_label in subject_sessions:
                session_label = session_label.removeprefix('ses-')
                if sessionwise:
                    # Include the anatomical as well
                    report_spec = data.load('reports-spec.yml')
                    html_report = f'sub-{subject_label}_ses-{session_label}.html'
                else:
                    report_spec = data.load('reports-spec-func.yml')
                    html_report = f'sub-{subject_label}_ses-{session_label}_func.html'

                report_error = run_reports(
                    output_dir,
                    subject_label,
                    run_uuid,
                    bootstrap_file=report_spec,
                    out_filename=html_report,
                    reportlets_dir=reportlets_dir,
                    errorname=f'report-{run_uuid}-{subject_label}-func.err',
                    subject=subject_label,
                    session=session_label,
                )
                # If the report generation failed, append the subject label for which it failed
                if report_error is not None:
                    errors.append(report_error)

    return errors
