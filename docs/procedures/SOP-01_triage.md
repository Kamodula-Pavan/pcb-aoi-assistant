# SOP-01 AOI finding triage

## Purpose
Every finding raised by automated optical inspection (AOI) must be reviewed by an operator before a bare board moves to the next step. This procedure sets the order of review and who decides.

## Review order
Review critical findings first, then major, then minor. Within one severity, review the oldest board first so no board waits longer than 30 minutes at the review station.

## Severity levels
Open and short are critical because they change the circuit. Spur and spurious copper are major because they can turn into a short after etching variation or handling. Mousebite and pin hole are minor unless they reduce trace width by more than 25 percent.

## Operator decisions
The operator can mark a finding as confirmed, false call, or escalate. A false call needs a short note that says what the machine saw, for example dust or a registration shift.

## Escalation
Escalate to the process engineer when the operator is unsure, when one board has more than 5 confirmed critical findings, or when the same defect type appears on 3 boards in a row from the same line.
