"""Expose the Cross22 simulator's log progress to Snakesee."""

import re

from snakesee.plugins.base import ToolProgress, ToolProgressPlugin


class Cross22Progress(ToolProgressPlugin):
    tool_name = "cross22"
    iterations = re.compile(r"^Running iterations: ([1-9]\d*) iterations$", re.MULTILINE)
    progress = re.compile(
        r"\{\s*(\d+(?:\.\d+)?)%\}\s*\[[ #]+\]\s*"
        r"\(\d+(?:\.\d+)?s < (\d+(?:\.\d+)?|inf)s\)"
    )

    def can_parse(self, rule_name: str, log_content: str) -> bool:
        return rule_name == "simulate" and self.iterations.search(log_content) is not None

    def parse_progress(self, log_content: str) -> ToolProgress | None:
        iterations = self.iterations.search(log_content)
        # Recent progress updates are at the end, including when a write is incomplete.
        updates = self.progress.findall(log_content[-4096:])
        if iterations is None or not updates:
            return None

        total = int(iterations[1])
        percent, eta = updates[-1]
        percent_complete = float(percent)
        return ToolProgress(
            items_processed=round(total * percent_complete / 100),
            items_total=total,
            unit="steps",
            percent_complete=percent_complete,
            estimated_remaining_seconds=None if eta == "inf" else float(eta),
        )
