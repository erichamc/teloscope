# {{TITLE}} Experiment Notebook

- Created: {{DATE}}
- Experiment slug: `{{SLUG}}`
- Task capsule: `{{TASK_ROOT}}`
- Notebook path: `history/{{SESSION_NOTEBOOK}}`
- Index path: `history/experiment_notebook.md`

## 1. Task Specification

### 1.1 Primary Task
{{TASK_SPEC}}

### 1.2 Success Criteria
- Define concrete, testable conditions for calling a run successful.
- Include both metric thresholds and expected behavior signatures.

### 1.3 Constraints and Non-goals
- List hard constraints (compute, wall time, environment assumptions).
- List non-goals to prevent scope drift.

## 2. Task Elaborations

Use this section to capture clarifications, refinements, and hypothesis updates over time.

### YYYY-MM-DD HH:MM
- Elaboration:
- Why this matters:
- Config implications:

## 3. Variant Lifecycle

The table between the markers is generated from immutable variant, registry,
event, and assessment records. Refresh it with `biomarl-experiment notebook-sync`.
Do not edit the generated block by hand.

<!-- biomarl:variants:start -->
| Variant | Parent | Scientific Delta | Hypothesis | Validation | Lifecycle | Authoritative Records |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | No variants prepared yet |
<!-- biomarl:variants:end -->

## 3.5 Plausibility Validation Ledger

Summarize scientific review decisions and link the authoritative plausibility
report. Fingerprints, blockers, and full warning details remain in the linked
variant/report records.

| Date/Time | Variant/Set | Verdict | Material Risks or Accepted Exceptions | Report |
|---|---|---|---|---|

## 4. Run-by-Run Assessments

### Variant `<variant_id>`
- Assessment report:
- Evidence relevant to the task hypothesis:
- Success verdict: `successful | not successful | inconclusive`
- If not successful, likely reasons:
- Decision: `continue | revise | replicate | promote | stop`
- Next variant or change to test:

## 5. Failure Analysis (Unsuccessful Configurations)

Track why configurations were not successful and what changed next.

| Variant | Observed Failure Mode | Evidence | Likely Cause | Proposed Fix |
|---|---|---|---|---|

## 6. Rolling Observations (Living Section)

Append new entries chronologically as experiments progress.

### YYYY-MM-DD HH:MM
- Observation:
- What worked:
- What did not work:
- Follow-up idea:

## 7. Technical Gotchas vs Skill Instructions

Track friction points where reality conflicted with current skill instructions so instructions can be improved later.

| Date/Time | Gotcha | Evidence (error/symptom) | Skill Instruction That Conflicted | Workaround Used | Proposed Skill Instruction Update |
|---|---|---|---|---|---|

### 7.1 Escalation / User Intervention Log

Record commands that triggered user intervention or privilege escalation, plus likely reason and a prevention example.

| Date/Time | Command Triggering Intervention/Escalation | Why It Likely Needed Intervention | Prevention Example for Future Runs |
|---|---|---|---|

## 8. Key Findings (Synthesis)

Keep this section current. It should summarize the state of the research so far.

### 8.1 What Was Done
- Which configurations were trained and assessed.

### 8.2 What Worked
- Config patterns with positive evidence.

### 8.3 What Did Not Work
- Config patterns with negative or flat evidence.

### 8.4 Essential Takeaways
- Core insights that should guide future experiments.

### 8.5 Highest-Priority Next Runs
1. 
2. 
3. 
