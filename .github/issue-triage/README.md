# Core issue triage

Core issues can use multiple work labels. The bot uses one `category` to
evaluate priority and proposes labels from Core's allowlist. `needs-repro` marks
missing information that blocks investigation and is cleared once enough
evidence is available.

The [triage skill](skills/core-triage/SKILL.md) defines classification and
priority. The bot can assign an empty Priority only in the initial issue-creation
run. Later runs recommend a priority in their comment. Automatic High requires
a bug or regression with concrete evidence and high confidence. Maintainers
assign Urgent in every category and High outside bug reports.

Initial High assignments and evidenced Urgent recommendations alert Slack with
only the repository, issue link, and priority action. Set the organization Actions
variable `SLACK_ISSUE_TRIAGE_CHANNEL_ID` with access for Core, make `SLACK_BOT_TOKEN`
available to Core, and invite that bot to the channel. Dry runs, edits, and
reopens do not send alerts. Rerunning only `notify-priority` can resend the
original alert.

Issue-event workflows and normal triage configuration load from the repository's
default branch. Changes merged to `develop` take effect when promoted there.
