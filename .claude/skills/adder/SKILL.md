---
description: Pick the cheapest capable model and the cheapest place to run a task (inline vs delegated subagent), using a cache-aware cost model. Use when explicitly asked to route, delegate, or minimise cost for a specific task.
argument-hint: [task description]
allowed-tools: Bash(adder policy:*), Bash(adder outcomes record:*), Agent, Read, Grep, Glob
disable-model-invocation: true
---

# Route: $ARGUMENTS

## Get the plan

Run this with the Bash tool, with the task between the two `ADDER_TASK` lines
exactly as the user wrote it:

```bash
adder policy -- "$(cat <<'ADDER_TASK'
the task, verbatim
ADDER_TASK
)"
```

The quoted heredoc is the point. The task is the user's own words, and words
like `` `make clean` `` or `$(...)` inside double quotes are run by the shell,
not passed along. That is why this is not pre-computed into the prompt: Claude
Code inserts the arguments into a pre-run command unescaped. The arithmetic is
done locally and costs no model tokens beyond this one call. Do not recompute
or second-guess it.

## Act on it

**If the plan says INLINE, or says the saving does not clear routing overhead:**
just do the task yourself, now. Do not delegate. Say one short sentence about
why routing was skipped. Routing something that costs more to route than to do
is the single most common way a router loses money.

**If the plan says DELEGATE and the saving clears overhead:** dispatch with the
**Agent** tool, passing the named agent as `subagent_type` exactly as the plan
prints it: `route-t1`, or `adder:route-t1` when the plugin supplies the tiers.
Pass `model` as the family alias the Agent tool accepts, not the full id the
plan prints: `claude-haiku-*` is `haiku`, `claude-sonnet-*` is `sonnet`,
`claude-opus-*` is `opus`. Every version takes the alias; some declare the
parameter as an alias-only enum and refuse a full id. Passing it explicitly
keeps the choice deterministic and visible in the transcript.

Write the brief so the subagent needs nothing from this conversation: it has a
fresh context and cannot see anything here. State the goal, the paths, the
constraints, and the shape of the answer you want back.

Ask for a **compact** result — findings and `file:line` citations, not file
contents. The subagent's reply is re-read on every remaining turn of this
session, so a verbose reply erases the saving that justified delegating.

**If the plan lists cheaper cross-vendor subagents:** that block is
information, not a dispatch instruction. The `model` argument of the Agent tool
only accepts Claude models — a GPT or open-weight model is reachable from here
only through an MCP tool or an external call, and its prices in that table come
from an aggregator, not a first-party list. Dispatch the named Claude agent as
above. Mention the alternative only if the user asked how to spend less.

**If the subagent replies `ESCALATE: <reason>`:** dispatch once more at the next
tier up (route-t0 → route-t1 → route-t2), including the reason in the new brief.
Escalate at most once. If a tier already edited files before escalating, tell the
next tier exactly which files it touched.

## Record the outcome

After the task finishes, log it so the escalation gate calibrates on real data
instead of a guess (`p_fail` starts at a cautious 0.5 prior and converges as
history accumulates):

```bash
adder outcomes record --tier T1 --model claude-sonnet-5-6 --project <name>
adder outcomes record --tier T0 --model claude-haiku-5-5 --project <name> --escalated
```

Pass `--escalated` if that tier replied `ESCALATE`; leave it off if the tier
finished the work. One line per dispatch.

If you would rather not log by hand, `adder outcomes import --write` recovers
the same rows from the transcripts — every `Agent` dispatch, the tier it went
to, and whether the result was an error or an `ESCALATE:` reply. It is
idempotent, so run it whenever. What it cannot see is a subagent that returned a
confident wrong answer and was believed; neither can a hand-written record, so
the derived rate is a lower bound either way.

Recording is what makes adder adaptive over time — until a tier has history, `p_fail` stays on a
prior and the router is forbidden from routing below whatever the classifier
asked for, however cheap the rung looks.

`adder outcomes` with no arguments shows the calibration and, more usefully, how
far each tier still is from being allowed to take work: how many more runs it
needs and what failure rate it has to beat.

## Verify

After dispatch, confirm the model that actually ran. An organisation
`availableModels` allowlist, or `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` in the
environment, silently substitutes a different model — so treat the agent's own claim
about which model it is as unreliable.
