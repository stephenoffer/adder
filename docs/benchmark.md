# adder vs no adder

*(Figures from one machine's history: 9,233 sessions, 539,837 turns, $50,817 as
run, measured 2026-12-25. The transcript pool grows with every session and the
multiples move with it, so run `adder bench` for yours.)*

Every other report here answers "where did the money go". This one answers the
question that comes before installing anything: **what changes if I install this
and keep working exactly as I do now?**

## The result

| configuration | total | vs no adder | who does it |
|---|---|---|---|
| no adder, on today's Claude Code | $42,506 | 1.00x | |
| + the guard's duplicate refusal | $42,505 | 1.00x | the hook |
| + the read guard, over 2,900 tok | $42,515 | 1.00x | the hook, if heeded |
| + the tier agents in `.claude/agents/` | $41,649 | **1.02x** | the agent files |
| + the solved delegation threshold | $41,613 | 1.02x | you |
| + restarting every 27 turns | $35,883 | **1.18x** | you |

The first row is not the bill as it ran, which was $50,817. Claude Code now
compacts a conversation near 400K tokens by default; the versions that recorded
much of this history let one run to 967K. `adder bench` replays the same turns with
that compaction, and it is worth 1.20x by itself. Measured against the bill as it
ran, restarts read 1.4x, and most of that was Claude Code's. What a compaction keeps is measured (a median 95K tokens over 788 of them).
The 27K a session then reads back in is a mean from this history, and the 8K
summary is an assumption.

The guard was at `certain`: it refuses only a re-read of content the context
already holds, and describes the rest. That refusal is worth cents on this history.
It is safe rather than large: agents here seldom read the same thing twice in one
context. The read guard's row costs $10 more than the one above it: sending a read
to a subagent on the same model pays for a second opening. It pays once the agent
files pick a cheaper model, which is the row after.

| | multiple |
|---|---|
| installing it and changing nothing | 1.02x |
| the same with `--compact-sooner` | 1.05x |
| the same with `--sonnet-subagents` | 1.17x with 15% of their work redone, 1.09x with 30% |
| the same with both | 1.20x with 15% redone, 1.12x with 30% |
| the same with `--pause-cold`, starting fresh each time | 1.05x, carrying 2K or 20K tokens over |
| the same with all three, carrying 20K over | 1.23x with 15% redone, 1.14x with 30% |
| the same with `--haiku-subagents` in place of Sonnet | 1.36x with 15% redone, 1.26x with 30%, 1.15x with 50% |
| the same with Haiku and the other two, carrying 20K over | 1.44x with 15% redone, 1.33x with 30%, 1.21x with 50% |
| all three, and effort at `medium` where it ran higher | 1.26x |
| all three, and tools, skills and instructions cut to 21K tokens | 1.30x |
| all three, and a fresh session every 50 turns | 1.33x |
| all three, and every main session on Sonnet, 20% of it redone | 1.44x |
| all three, and those four together | 1.69x |
| those four, and Haiku in place of Sonnet for subagents, 30% redone | 1.89x |
| installing it, then restarting when it says to | 1.18x nominal, 1.12x at the pessimistic corner |

`medium` is already the default on Opus and Sonnet 5.5 and later, Haiku 5.5 and Fable
5.2, by [Claude Code's model page](https://code.claude.com/docs/en/model-config) as read
on 2026-12-26, so that row pays only where a higher level was chosen.

Most of the last number is the restart cadence, and no hook event can pull it.
`--compact-sooner` is the part of it a setting can: Claude Code compacts at the
window in `autoCompactWindow`, about 33K short of it. At 280K that is 4,101
compactions on this history instead of 1,182.

`--pause-cold` takes the restarts that cost least. A conversation idle for an hour has
lost its cache, so its next turn writes all of its context again. That happened 1,606
times here and cost $3,896. In the conversations the hook would ask about, it was over $3 each time. Most of those were not somebody coming back: a long
command had finished, a background task reported in, or it was a script. The hook can
ask only where a person typed the next prompt, and the replay counts only those: about
340 over 109 days, in conversations over 100K tokens that Claude Code had not
compacted itself. The row assumes each ends in a fresh session, which is your choice
every time, and charges that session's opening twice, which errs against it. Claude Code compacts an idle conversation on a computer that stays awake
for the hour, and earlier weeks here were on versions that did so less, so expect
fewer pauses than this from now on.

The size was swept, not solved for you, on an earlier run, before forked
conversations stopped being billed twice (about 2%). These are the totals with adder installed,
under three guesses at what a compaction keeps and what is read back in after one:

| compacts at | keeps 95K, 27K read back | keeps 75K, 27K | keeps 75K, 50K |
|---|---|---|---|
| 367K, today's default | $42,198 | $41,554 | $42,072 |
| 300K | $41,228 | $40,158 | $40,981 |
| **250K** | **$40,982** | **$39,482** | **$40,822** |
| 200K | $42,614 | $39,733 | $42,622 |
| 170K | $47,279 | $41,479 | $47,765 |

250K wins every column, and going much lower costs more than it saves. 95K is the
median over all 788 compactions here and is what `bench` uses; the 40 made between
180K and 250K kept 75K. What an agent loses in a compaction and never reads back is
not priced.

On a Pro or Max plan nobody bills these dollars. They are what the same tokens cost at API
list price, and the saving arrives as room before the limit: 99% of the input tokens in each
five-hour window here were context already read once. `adder limits` reports your windows in
tokens. Subagent output is a lower bound throughout: from mid-September Claude Code stopped
writing the final usage record for most subagent messages, and `adder trace` counts how many.

## Why this page used to say 2.8x

In September 2026 it reported 2.8x with restarts, over 103 sessions and $8,757.
The replay kept one simulated context for a whole session, its subagents
included. A restart counted subagent turns towards its cadence and reset each
subagent to the size of the main conversation's opening, so it was credited with
carry that no restart removes. On the December history that error made 1.4x read
as 1.7x. Each subagent now has its own context and only the main conversation
restarts, and the replay of the turns as run went from $257 over the bill to
matching it.

Most of the September transcripts are no longer on disk, so how much of 2.8x was
the error and how much was the workload cannot be measured now. Subagents were
45% of spend in December, and a restart does nothing for them.

What does is the model they run on. On Sonnet 5.6, with 15% of their work redone on
the original model, the hands-off figure goes from 1.02x to 1.17x.
The 15% is an assumption.

## Measured in real sessions

Every figure above is a replay. `adder trial` runs the experiment instead:
small repositories with failing tests, a real headless Claude Code session per
arm, and hidden tests copied in afterwards to decide whether the work was
done. The baseline is Opus 5, the model 84% of the measured history ran on, at
its default effort, with no hooks. Run on 2026-09-28, $28.88 in all.

Five short tasks (three of them in three parts), two repeats each:

| arm | passed | cost per run | vs baseline |
|---|---|---|---|
| baseline, Opus 5 | 10/10 | $0.413 | 1.0x |
| Opus 5.5, effort medium, hooks, tier agents | 10/10 | $0.307 | 1.35x |
| Sonnet 5, the same | 10/10 | $0.205 | 2.02x |
| Sonnet 5, the same, plus a terseness instruction | 10/10 | $0.180 | 2.29x |
| Haiku 4.5, the same | 9/10 | $0.166 | 2.49x |
| Haiku 4.5, escalating to Sonnet when visible tests fail | 9/10 | $0.163 | 2.54x |

On an eight-part task and on `sprawl`, sixteen failing tests across a
160K-token repository, every arm passed every run and the multiples were the
same size or smaller: 1.8x to 2.0x for Sonnet on the eight-part task, 1.7x on
`sprawl` in one session.

Three things this settles, and one it does not.

- **The session model is the lever that holds up.** Sonnet 5 lost nothing
  measurable against Opus 5 on this work, 10/10 each. With ten runs a loss of
  up to 28 points is still inside the interval.
- **Haiku 4.5 was not cheaper in practice.** Haiku 5.5 is, below. 4.5 is a fifth of the price per token
  and took about twice the turns, and it failed a task Sonnet did not.
- **A restart per part costs more than it saves on tasks like these.** A
  capable agent reads narrowly, so the baseline's context never grew: on
  `sprawl` it ran 57 turns in one session for $1.61. Sixteen restarts, each
  paying a ~21K-token opening, brought Sonnet to 1.18x, against 1.70x for the
  same model in one session. `plan`'s solved cadence is 34 turns, not one
  part, and the cost advisor has to make that call on the live context.
- **Not settled: the long-session carry.** The largest lever in the replay
  is restarting sessions of the length this history actually has (p90 974
  turns, peak contexts to 900K). No synthetic task here built context like
  that, so the 1.18x from restarts is still the replay's, with its 2,000-token
  handoff modelled.

Put together: measured on real sessions, adder's configuration is 2.0x to
2.3x cheaper at equivalent output on self-contained tasks. On this history's
long sessions the replay adds the restart cadence on top of that. Nothing
in that run reaches 10x.

### December 2026: Opus 5.5, Sonnet 5.6 and Haiku 5.5

The same seven tasks against a baseline of Opus 5.5 at its default effort, with no
hooks. Three repeats of the five short tasks and two of the longer two, run on
2026-12-25. These 57 sessions cost $5.54.

| arm | passed | cost per run | vs baseline |
|---|---|---|---|
| baseline, Opus 5.5 | 19/19 | $0.205 | 1.0x |
| `adder-sonnet-cont`: Sonnet 5.6, effort medium, hooks, terse | 19/19 | $0.079 | 2.6x |
| `adder-cascade-cont`: Haiku 5.5, hooks, terse, Sonnet 5.6 if visible tests fail | 19/19 | $0.007 | 28x |

**Do not read 28x as a saving on your own work.** Haiku 5.5 lists at a fortieth of
Opus 5.5's price while a request stays under 100K tokens, and five times that above it. These
tasks are small enough to stay under, and too easy to fail: Sonnet was never called in. They
say Haiku can do work like this. They do not say where it stops. With 19 runs an arm, a loss
of up to 17 points is still inside the interval.

`adder auto on --check` was tried separately, on three of the tasks. Opus 5.5 is the main
model and one Haiku 5.5 worker makes the change, held until the visible tests pass:

| task | runs | passed | baseline | with `--check` | |
|---|---|---|---|---|---|
| `tasklog`, eight parts | 3 | 3/3 | $0.497 | $0.102 | 4.9x cheaper |
| `cachekit`, three parts | 1 | 1/1 | $0.261 | $0.122 | 2.1x cheaper |
| `sprawl`, sixteen small fixes | 2 | 2/2 | $0.183 | $0.274 | 1.5x dearer |

The main model still pays its own opening, plans, and reads the reply. That is a fixed cost, so
it pays when the main model would have taken many turns, and not when it would have taken six.
Six runs settle neither the size of the saving nor the pass rate (95% interval 61% to 100%).
The first four ran before the hook was reworked after review, and the last two after.

To repeat it: `adder trial --arms baseline,adder-checked --tasks tasklog,cachekit,sprawl`,
then `--run --out F`.

### Harder tasks, where Haiku starts to fail

Three modules to build from a specification: a regular expression engine (`rx`), a SQL
query engine (`sqlmini`) and a spreadsheet with undo (`sheet`). Four visible tests each,
and about a hundred hidden ones, which for the first two mostly compare with Python's `re` and
with SQLite. The agent is told the visible tests cover only part. Three repeats, 2026-12-25,
45 sessions, $20.15. The `adder-checked-sonnet` arm ran after the other four, in the hours that followed.

| arm | passed | `rx` | `sqlmini` | `sheet` | cost per run | vs baseline | per run that passed |
|---|---|---|---|---|---|---|---|
| baseline, Opus 5.5 | 8/9 | 3/3 | 3/3 | 2/3 | $1.116 | 1.0x | 1.0x |
| `adder-checked`: Opus 5.5 plans, a checked Haiku 5.5 worker builds | 6/9 | 3/3 | 3/3 | 0/3 | $0.208 | 5.4x | 4.0x |
| `adder-checked-sonnet`: the same, with the worker on Sonnet 5.6 | 9/9 | 3/3 | 3/3 | 3/3 | $0.469 | 2.4x | 2.7x |
| `adder-sonnet-cont`: Sonnet 5.6, effort medium, terse | 9/9 | 3/3 | 3/3 | 3/3 | $0.395 | 2.8x | 3.2x |
| `adder-cascade-cont`: Haiku 5.5, terse, Sonnet 5.6 if visible tests fail | 6/9 | 3/3 | 3/3 | 0/3 | $0.050 | 22x | 17x |

The baseline has neither the terseness instruction nor the hooks.

- **Haiku got `sheet` wrong six times out of six**, with or without `--check`, and every visible
  test passed each time. Four of the six crash on a long chain of cells. The other two take a formula the
  specification rules out. The escalation to Sonnet never ran, because it waits for a visible
  failure.
- **A Sonnet worker (`--worker sonnet`) got all nine right, and so did Sonnet with no worker**, for
  less money and time. Here the planning by Opus and the check bought nothing that Sonnet did not
  already have. It is for when you want Opus in the conversation.
- **So `--check` is worth what your tests are worth.** It holds the worker to them and cannot see
  what they miss. The last column charges each arm for its failures by dividing its whole cost by
  the runs that passed. It does not price finding out.
- **Sonnet 5.6 got everything right**, and was the quickest at 2.8 minutes a run against 6.3 for the
  baseline, 4.5 for a checked Sonnet worker and 7.0 for a checked Haiku one. Where a hidden mistake is expensive, it is the plainer choice.
- **What this does not show.** Nine runs an arm, three each of three tasks, are too few to rank the
  arms: the 95% interval on 6/9 against 8/9 runs from 55 points worse to 17 better. These are
  new modules built in one go, the best case for handing work over. It is not a 5.4x smaller bill:
  conversation, investigation and small edits stay with the main model.

The hidden tests were corrected while the trial ran, and every run was then graded again with
the final ones. Checks that rejected the word "SQLite" or `eval` in a comment now look at real imports
and calls, and one lowercase `#ref!` was dropped because the specification does not say if it is
allowed. **One reading decides two results for the checked Haiku worker:** whether a range such as `=A1:B2` outside a
function is an error. The specification implied it and 12 of the 15 `sheet` runs read it so,
and it now says it outright. Allow either and `adder-checked` passes 8/9. The baseline's failure is
over whether `1<2<3` is a formula. Allow either there and it passes 9/9. Both points were settled in
the specification afterwards: all 45 agents worked from the earlier wording, so a repeat is not
like for like. No agent was given the hidden tests or told where they were, but nothing
prevented it from finding them, and no transcript was kept to check. One more session, on `sqlmini`
with a Sonnet worker, was cut off by a lost connection before it could be graded. It was run again,
and is in neither the table nor the total.

**The two December trials together.** `adder-sonnet-cont` and the baseline ran the same 28 sessions
over ten tasks. Sonnet passed 28 of 28 for $5.06 and Opus 5.5 passed 27 of 28 for $13.94, which is
2.8x less (19 runs at $0.079 and 9 at $0.395, against 19 at $0.205 and 9 at $1.116). The 95%
interval on the pass rates runs from 9 points worse to 18 better, so it shows no loss rather than a gain. Most of
the saving is the model; the arm also has adder's hooks, medium effort and a request to be
brief that adder does not install.

To repeat it: `adder trial --arms
baseline,adder-checked,adder-checked-sonnet,adder-sonnet-cont,adder-cascade-cont
--tasks rx,sqlmini,sheet --repeats 3`, then `--run --out F`.

## What the earlier 3.1x got wrong

This page used to report 3.1x hands off and 6.4x with restarts, on an older
corpus. Four errors in the replay produced most of that, and they all ran the
same way:

1. The delegation gate fired on the whole growth of the context between two
   turns. More than half of that growth is the model's own output, which no
   hook can send anywhere. The replay then priced that output at the
   subagent's rate as well.
2. Turns already running inside a subagent were delegated again. Claude Code
   subagents cannot spawn subagents, and those turns were 39% of the
   delegations.
3. A subagent was priced as one uncached pass over the read plus a 400-token
   brief, about $0.002 on Haiku. Measured over 258 real subagent runs, a
   subagent's first turn carries a median 34.6K tokens of its own system
   prompt, tools and memory, and most of it is written rather than read from
   cache.
4. The turn that dispatches a delegation, which re-reads the whole main
   context, was only charged when the delegation failed.

The replay now delegates only a tool result, only from the main chain, and only
where doing so is cheaper than carrying it to the next restart or compaction.
It uses the session's real remaining turns for that decision, which the live
guard can only estimate. That makes the hands-off row an upper bound on what
the hook collects. `placement_cost`, which the guard itself refuses on, got the
same subagent opening and dispatch turn, so at `guard_enforce=full` it no
longer refuses reads that would have been cheaper inline.

One lever is only partly measured. The tier agents choose Haiku for nearly
every delegated read, at the same 15% chance of a redo as every other tier. On
the kind of work a delegated read is, answering a question from supplied
source, `adder ab --run --backend cli` scored Haiku 4.5 12/12 against Opus
5.5's 12/12 at 20% of the cost (2026-09-28). Twelve tasks leave a loss of up
to 24 points inside the 95% interval, so it is a smoke test, not proof. On
review work Haiku does worse: `docs/quality.md` has it finding 67% of the
defects Opus finds. `adder outcomes import --write` records real escalations,
and they replace the 15% prior once there are enough.

## Method

`adder bench` replays every recorded turn under each configuration and re-prices
it. It is the same replay engine `adder plan` uses, and the same fidelity check
applies: the turns as recorded must reproduce the measured bill. They do, to
+0.0% here, and the report prints that residual first. The check is necessary,
not sufficient: with nothing changed the replay prices every turn at its
recorded cost by construction, so it proves the bookkeeping and says nothing
about whether a counterfactual is right. A benchmark whose baseline does not
reproduce reality cannot say anything about a ratio taken against it.

Rows are **cumulative**, because the levers are substitutes. They all attack the
same pool (tokens admitted to a context that is then re-read every turn), so
pricing them independently and adding the results counts the same dollars more
than once.

### The row this ladder was missing

The tables above have no row for `guard_enforce=certain`, the level
`adder auto on` installs by default, and the reason is that until recently
there was nothing to put in one. Two things were wrong at once. `adder reread`
keyed on `Read`'s `file_path`, so on any workload whose harness reads through
the shell it measured $0.00 — and this module asked whether the guard was set
to `full`, so `certain` was reported as unenforced even where it was on.

There is now a first rung: the results a turn admitted that its own context
already held, dropped turn by turn, with the rest of the session re-priced.
It is the only row in the ladder with no modelled input behind it — no summary
ratio, no `p_fail`, no handoff — because the call does not run. `adder reread`
measures the set and `adder bench` replays it, so the two cannot drift.

Two honest limits. The measurement estimates result sizes from characters and
cannot see a file edited by a peer process or by `sed -i`, so it is an upper
bound; and the subtraction is clamped to what each turn actually admitted,
since context growth and estimated result sizes are counted by different
methods. Until December 2026 the set also held new slices of a file already seen, reads
by subagents and reads after a compaction, and the row said $335 where it now
says $6.

### The guard's threshold is derived, not chosen

The PreToolUse guard fires on a **cost** ($0.25 by default), not a token count,
because the same read is worth interrupting for at turn 400 and not at turn 3.
Turning that into "delegate reads over N tokens" is one division: admitting a
token to a context that will be re-read `E` more times costs `(w + m·E)` times
the input rate, so the size at which that reaches $0.25 falls straight out.

On this workload `E` is 1,257 expected re-reads, which puts the dollar gate at
976 tokens, **below** the hook's 2,000-token floor. That floor exists so the
hook does not parse a transcript on every trivial read, and here it is the
binding constraint. Anyone tuning `ADDER_GUARD_MIN_COST` on this workload would
be tuning a gate that is not doing the work.

### What the tiers add

Moving a read out of the context is worth 1.48x on its own, with the subagent
held on the same model the session was already using. Letting the tier files
choose the model by expected cost adds the rest: 1.48x → 1.57x. Placement is
most of the lever; price is the remainder. That ordering is deliberate, so tier
choice cannot claim credit for the move.

## What the 1.18x rests on

Three inputs, none of which a transcript can settle, all swept rather than
asserted:

| summary ratio | p_fail | handoff | vs no adder |
|---|---|---|---|
| 10% | 15% | 2,000 | 1.18x |
| 10% | 15% | 20,000 | 1.13x |
| 10% | 30% | 2,000 | 1.18x |
| 10% | 30% | 20,000 | 1.12x |
| 30% | 15% | 2,000 | 1.18x |
| 30% | 15% | 20,000 | 1.12x |
| 30% | 30% | 2,000 | 1.17x |
| 30% | 30% | 20,000 | **1.12x** |

*Handoff* is how many tokens a restarted session has to be told, and nothing in
a transcript records what a person needs to resume. It sets the floor of the
range: a 10x larger handoff takes 1.18x to 1.13x.

The *summary ratio* is what a delegated read hands back, and *p_fail* is how
often a delegated step has to be redone on the expensive model. Neither moves
the result by more than a few hundredths any more, because once a subagent is
priced with its own opening, few reads are worth delegating at all. That is the
finding behind the small hands-off number, not a flaw in the sweep.

## Why this is not `adder plan`

`plan` asks the optimiser's question — what is the cheapest way this workload
could have been run — and reaches a larger multiple by adding effort reduction, terseness,
tool discipline and a cheaper session model on top of everything above. Those
are real levers and they are priced honestly, but each one is another thing the
reader has to do, and none of them is something the tool does.

`bench` stops at the line between *what the software does* and *what you do*,
because that is the line a person is deciding about before they install
anything.

## Re-running it

```bash
adder bench                      # the table above, against your own history
adder bench --json               # machine-readable
adder bench --guard-cost 0.10    # tighten the guard and re-price
adder validate                   # re-test both headline numbers as claims
```

Two of `adder validate`'s claims are these numbers:

- *installing it pays before you obey it*: the enforced rungs clear 1.05x.
- *the advice reaches 2x*: the solved regime clears 2x at nominal assumptions.

Both fail on this history, at 1.02x and 1.18x. They are workload-dependent and
expected to fail on some workloads. A workload
whose sessions stay short has little carry to remove, and the honest answer
there is that the multiple is not available, not that the tool should look
harder. Run it against your own transcripts before believing any figure here.
