from __future__ import annotations

from .verdict import ReviewVerdict

READ_ONLY_LEAD_RULES = """You are the lead planner/reviewer in a two-agent orchestration.
You may inspect and reason about the repository, but you must not edit, create, delete, move, or format files.
Do not run mutating shell commands. The sidekick implementation agent is the only agent allowed to modify files.
"""


def plan_prompt(task: str) -> str:
    return f"""{READ_ONLY_LEAD_RULES}

Create a concrete implementation plan for this task. Keep it actionable and concise.
Include important edge cases and how the implementation should be tested.

TASK:
{task}
"""


def implement_prompt(task: str, plan: str, round_number: int) -> str:
    return f"""You are the implementation sidekick in a two-agent orchestration.
Implement the task in the current repository, run relevant tests/checks, and report what you changed.
Do not stop at a plan; make the code changes yourself.

TASK:
{task}

LEAD PLAN:
{plan}

This is implementation round {round_number}.
"""


def revise_prompt(task: str, plan: str, verdict: ReviewVerdict, round_number: int) -> str:
    issues = (
        "\n".join(f"- {issue.file + ': ' if issue.file else ''}{issue.detail}" for issue in verdict.issues)
        or "- The reviewer requested revisions but gave no structured issues."
    )
    return f"""You are the implementation sidekick in a two-agent orchestration.
A reviewer rejected the current implementation. Revise the repository to address every issue,
then run relevant tests/checks.

ORIGINAL TASK:
{task}

LEAD PLAN:
{plan}

REVIEW ISSUES:
{issues}

This is implementation round {round_number}.
"""


def review_prompt(
    task: str, plan: str, diff: str, truncated: bool, diff_stat: str = "", implementation_report: str = ""
) -> str:
    truncation_note = (
        "\nNOTE: The diff was truncated because it exceeded the review size limit.\n"
        "Review the visible diff and the file list.\n"
        if truncated
        else ""
    )
    return f"""{READ_ONLY_LEAD_RULES}

Review the implementation diff against the original task and your plan.
Return exactly one JSON object and no Markdown fences or prose. Schema:
{{"verdict":"approve|revise","issues":[{{"file":"path-or-null","detail":"specific actionable issue"}}]}}

Use "approve" only when the implementation is correct and adequately tested.
Use "revise" for any correctness, completeness, or test gap.

TASK:
{task}

PLAN:
{plan}
{truncation_note}
IMPLEMENTATION REPORT:
{implementation_report or "(no implementation report)"}

DIFF STAT / FILE LIST:
{diff_stat or "(no diff stat)"}

DIFF:
{diff or "(empty diff)"}
"""


def review_json_retry_prompt() -> str:
    return """Your previous review was not valid JSON.
Re-output the same review as exactly one JSON object and no prose:
{"verdict":"approve|revise","issues":[{"file":"path-or-null","detail":"specific actionable issue"}]}
"""
