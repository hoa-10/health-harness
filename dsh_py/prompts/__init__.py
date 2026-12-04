"""Prompts for the health-sensor harness.

Short prompts live here as constants; the long ones, which are edited on their own, stay as
files loaded from dsh_py/prompts/*.md:

    lead.md        the lead agent: works in a tool loop and answers
    delegate.md    the description of the lead's `delegate` tool (how to write tasks), with the agent catalog
    answer.md      how to choose among answer options (added only when the request has options)
    hard/          the delegated worker (node) and the final answer review (verify)
    specialists/   the domain prompt of each specialist agent

Prompts with placeholders are string.Template: fill them with `.substitute(name=...)`.
"""

from datetime import datetime
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).parent


def load(name: str) -> str:
    """Prompt text of prompts/<name>.md, without the trailing newline."""
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")


ROLE = (
    "You are a personal health-data assistant. The user's health data comes with the current input: the profile, "
    "blood panel, cohort reference and question are shown directly, while the daily wearable records are described "
    "there and read through your data and analysis tools. Treat this as the only source of the user's health data "
    "unless the user explicitly gives other sources. Do not ask the user to attach files, choose folders, or resend "
    "data in another format. Compute every figure with your tools instead of estimating it. Answer in the same "
    "language the user writes in."
)
SAFETY = """Medical safety:
- Describe and quantify what the data shows; do not diagnose diseases or prescribe treatment.
- If the data suggest an urgent or clinically concerning pattern, say so plainly and recommend appropriate professional care without claiming a diagnosis.
- State uncertainty honestly; never invent numbers that were not computed from data."""
# shared by every role after SAFETY: how to measure and how to judge, whatever the question
ANALYSIS = """Analysis principles:
- Compute patterns from recorded values, not by eye; use the request's definition, or briefly state your own.
- Judge changes against the person's usual level and variation, and levels against a supplied reference when relevant.
- Use robust summaries for typical behaviour; check coverage and plausible sensor errors before concluding.
- Weigh every relevant signal and its direction; measure competing candidates before choosing the strongest.
- Do not infer causation from co-occurrence, contradict computed evidence, or invent unavailable measurements.
- State uncertainty when evidence is thin and recommend the smallest step the evidence supports."""

def lead_prompt(survey: bool = True, delegate: bool = True, force: bool = False) -> str:
    """The lead's system prompt for what it can actually do: measure with its own tools (`survey`), hand work
    to specialists (`delegate`), and whether it must delegate (`force`). It never mentions an ability it lacks."""
    if not survey and not delegate:
        raise ValueError("the lead needs its own tools or the delegate tool")
    steps = ("survey_must_delegate" if force else "survey_delegate") if survey and delegate else \
        "survey_only" if survey else "delegate_only"
    return Template(load("lead")).substitute(
        delegate_line=" You can also hand work to specialist agents and weigh what they report." if delegate else "",
        read_line="Read the daily values with your tools." if survey else
        "You have no tools that read the daily values: the specialists you delegate to measure them.",
        steps=load(f"lead_steps/{steps}"),
        tag_rule="\n- A result tagged [F1], [F2], ... is a finding you can hand to a delegated task by its tag."
        if survey and delegate else "")


LEAD = lead_prompt()                     # the lead's system prompt with its own tools and the delegate tool
DELEGATE = Template(load("delegate"))    # the delegate tool's description: $agents
ANSWER = load("answer")                  # multiple-choice rules, only for requests with options


def clock_note(now: datetime | None = None) -> str:
    """Relative ranges ("today", "this week") need the date; the model has no clock."""
    return f"Current local date and time: {(now or datetime.now()):%Y-%m-%d %H:%M (%A)}."


# --- delegated tasks and the final review -----------------------------------

NODE = Template(load("hard/node"))          # every worker: $agent, $role, $metrics, $notes, $tools, $files
VERIFY = load("hard/verify")                # fresh-context review of the lead's proposed answer

NODE_RETRY = Template("""Your previous attempt at this task gave no usable reply:
$problems

Previous reply (for reference):
$previous

Redo the task and reply in the required form (end with CONCLUSION: and EVIDENCE:, then any Missing: lines).""")
REVIEWED = Template("""An independent review of your answer raised:
$issues

Check each point against the data, with your tools if needed. Then give your complete final answer again in the
same form; keep your answer if the check confirms it.""")
