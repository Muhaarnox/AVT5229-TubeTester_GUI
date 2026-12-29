"""The check of a stage in LTspice, and whose it is.

A check belongs to the ONE stage it was started for: every parameter of it,
the readings or the model of its tube, the second tube of a pair. Its figures
stand beside that stage and beside no other, on the panel and in a report
alike: against the figures of another stage they read as a failed check. So
there is one check at a time, it knows its stage, and whoever shows or prints
it asks here. The figures of the program it is compared with are those of the
analysis it was started from: what the panel has analysed since is another
stage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from lm19.amp_engine import AnalysisResult
    from lm19.ltspice_verify import VerifyResult

# Why there is no check beside the stage on the panel, by the key of the words
# a report says it in.
NOT_CHECKED = "report.Na_no_verify"
CHECK_RUNS = "report.Na_verify_running"
CHECK_OF_ANOTHER_STAGE = "report.Na_verify_stale"
CHECK_NOT_FINISHED = "report.Na_verify_unfinished"
NO_CHECK_REASONS = frozenset({
    NOT_CHECKED, CHECK_RUNS, CHECK_OF_ANOTHER_STAGE, CHECK_NOT_FINISHED})


class StageCheck:
    """The last check started, as long as it is of the stage on the panel."""

    def __init__(self) -> None:
        # what the check is of, as the window tells one stage from another
        self._stage: Optional[tuple] = None
        self._why_none = NOT_CHECKED
        self.analysis: Optional["AnalysisResult"] = None
        self.result: Optional["VerifyResult"] = None

    def start(self, stage: tuple, analysis: "AnalysisResult") -> None:
        """A check of ``stage`` begins, from the ``analysis`` that stands on
        the panel. The one before is gone whatever comes of this one."""
        self._forget(CHECK_RUNS)
        self._stage, self.analysis = stage, analysis

    def finish(self, result: "VerifyResult") -> None:
        """LTspice has answered — of the stage the check was started for."""
        self.result = result

    def fail(self) -> None:
        """Nothing came of the check."""
        self._forget(NOT_CHECKED)

    def left_by(self, stage: Optional[tuple]) -> bool:
        """The stage on the panel is ``stage`` now (``None`` — there is
        none): whether that leaves a check behind, which is then dropped.
        One under way is asked when it has ended."""
        if self.result is None or stage == self._stage:
            return False
        self._forget(CHECK_OF_ANOTHER_STAGE)
        return True

    def _forget(self, why: str) -> None:
        self._stage = self.analysis = self.result = None
        self._why_none = why

    @property
    def why_not_printed(self) -> str:
        """Why a report of the stage on the panel has no check in it (one of
        ``NO_CHECK_REASONS``); "" — it has one."""
        if self.result is None:
            return self._why_none
        return "" if self.result.stage_run is not None else CHECK_NOT_FINISHED
