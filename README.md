<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/adder-logo-dark.png">
    <img src="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/adder-logo.png" alt="" width="112" height="112">
  </picture>
</p>

<h1 align="center">adder</h1>

**Your coding agent's bill is bigger than your dashboard says, and most of it is
avoidable.**

adder reads the transcripts your coding agent already writes to disk and prices
what your context is costing you. On Claude Code it also refuses the tool calls
that waste the money and routes the work that is left to the cheapest model
that can do it.

## Install

In Claude Code, as a plugin, with nothing else to install:

```bash
claude plugin marketplace add stephenoffer/adder
claude plugin install adder@adder
```

That gives you `/adder:doctor`, `/adder:context` and `/adder:route`, the tier
agents, and the read guard at `certain` once the plugin loads: it refuses a
re-read of a file the context already holds unchanged, and nothing that would
admit anything new. Run `/adder:init` once for the rest. It offers `--full`
and installs the Haiku `Explore` override, which a plugin cannot ship because
plugin agents are namespaced and cannot replace a built-in.

From PyPI, for the command line, or if you would rather not use plugins:

```bash
uv tool install adder-cli    # or pipx; the distribution is `adder-cli`, since
adder auto on --full         # bare `adder` on PyPI is an unrelated 2014 package
```

`auto on` installs the hooks, the agents and the same skills (as `/adder`,
`/adder-doctor`, `/adder-context`, `/adder-init`), prints every change first,
and `adder auto off` undoes it. If the plugin is also installed, `auto on`
notices and writes no second copy of the hooks.

Either way, no account, no API key, no model calls, no network, and no runtime
dependencies. The line that changes the bill is the one that turns on
enforcement.

Not ready to let a hook refuse a tool call? `adder auto on --shadow` runs the
whole decision, records what it would have refused, and refuses nothing.
[Getting started](docs/getting-started.md) walks through the first run.

**Not on Claude Code?** Codex CLI, Gemini CLI, Qwen Code, OpenCode, GitHub Copilot CLI,
Cline, Goose, Kilo Code and Pi sessions are found where those agents keep them, so `adder doctor` needs no setup there
either; `adder trace codex` picks one. Aider, an OpenTelemetry or Arize Phoenix trace, or any
log carrying token counts works too — point it at the file. To ask adder from
inside one of those agents, register its MCP server:
`adder mcp --print-config codex` prints the snippet, for thirteen clients.
`adder auto on` is Claude Code only. `adder hook --print-config codex` (or
`gemini`, `qwen`) prints a smaller guard to paste there: it refuses a re-read of
a file already in the context. On the Codex history it was checked against that
saved nothing; there the money is in shorter sessions (`adder savings codex`).
On Codex and Qwen Code, adding `--check "pytest -q" --worker MODEL` prints a cheap worker that
cannot finish while your tests fail, on any model you name. It has been run in both, with a
stand-in for the model, so what it saves there is unmeasured.
[agents.md](docs/agents.md) has the split.

**To put work on a cheaper model from any of them,** `adder work --check "pytest -q" "<task>"`
picks the cheapest good model your installed agents can use, by Arena rating and price, runs the
task on it, and moves to a better one if it gets stuck or your tests fail. `adder work --list`
shows the order without running anything. It needs no Claude model, and what it saves is not
measured yet ([models.md](docs/models.md#running-a-task-on-the-model-that-wins)).

## What it is worth

Replaying 539,837 recorded turns across 9,233 real sessions (December 2026):

| | spend | |
|---|---|---|
| as it actually ran | $50,817 | |
| the same turns on today's Claude Code | $42,506 | the baseline |
| after installing adder, guard at `certain` | $41,649 | 1.02x cheaper, hands off |
| if you also restart when it says to | **$35,883** | 1.18x cheaper |

The baseline is not the bill as it ran. Claude Code now compacts a conversation
near 400K tokens by itself; older versions let one run to 967K. That is worth 1.20x
on this history, and none of it is adder's.

**Installing it and changing nothing saves about 2% here**, and nearly all of that
is the agent files choosing a cheaper model for a delegated step. Refusing repeated
reads saves almost nothing, because agents here seldom read the same thing twice.
That is below the 1.05x `adder validate` asks for, so the claim that adder pays for
itself hands off fails on this history. The last row needs one thing from you, a
restart every few dozen turns, and the tool says when. At the pessimistic corner of
the three inputs no transcript can settle, 1.18x becomes 1.12x.

**These options do more.** Each trades something, so none is on unless you ask:

| `adder auto on` with | vs today's Claude Code | what it trades |
|---|---|---|
| `--compact-sooner` | 1.05x | compacts near 250K tokens, not 367K: about three times as many compactions, and each can drop detail |
| `--sonnet-subagents` | 1.17x, or 1.09x | subagents that name no model run on Sonnet 5.6; the two figures assume 15% and 30% of their work is redone |
| both | 1.20x, or 1.12x | both |
| `--pause-cold` | 1.05x | holds your first prompt, once, when a conversation over 100K tokens has sat for an hour and lost its cache; counts only if you then start fresh |
| all three | **1.23x**, or 1.14x | all of it |
| `--haiku-subagents`, in place of Sonnet | 1.36x, 1.26x, or 1.15x | those subagents run on Haiku 5.5, with 15%, 30% or 50% of their work redone |
| Haiku and the other two | **1.44x**, 1.33x, or 1.21x | all of it, on the least capable model |

The first two are hands off. `--pause-cold` asks: going on would write the whole
conversation again, over $3 each time here, so it shows that price beside what
starting fresh is worth, and sending the prompt again goes on. It would have asked
about 340 times in 109 days of this history. Claude Code can compact an idle conversation
itself, but only if the computer stays awake for the hour, and that is not in the
baseline, so expect less from this one on a machine that never sleeps.

How much work has to be redone is an assumption, and Haiku is the bigger guess: wrong
work is only redone if somebody notices, and nothing here checks those subagents.
`--check`, below, covers its own worker and no other. `auto off` takes every option back.

**A cheap worker that your tests check.** Run this at the top of a project, with the
command that tests it:

```bash
adder auto on --check "pytest -q"
```

Your main model still plans, and hands a code change to a worker on Haiku 5.5. The
worker cannot finish while the command fails. After three failures it is let go and
your main model takes over. In a small trial of real sessions, building three modules from
a written specification, it cost **5.4x less than Opus 5.5 alone, and got less right: 6 runs of 9
against 8**. It passed two of the modules every time and the third never, with every test it
could see passing. Per run that came out right it is 4.0x, before the cost of
finding the others. On shorter work it
ranged from 4.9x cheaper to 1.5x **dearer**, on many small edits.

Add `--worker sonnet` where a mistake your tests miss would be costly. On the same three modules
that passed 9 of 9 and cost **2.4x less than Opus alone**. Running the whole session on Sonnet
passed 9 of 9 too and cost 2.8x less, so the worker is for when you want Opus to plan.
This is the saving on work
you hand over, not on your whole bill, and no replay figure on this page includes it. It is only
as good as your tests ([benchmark.md](docs/benchmark.md#harder-tasks-where-haiku-starts-to-fail)).

**What is left after that is yours to choose.** `adder bench` prices each on your own
history. On this one, on top of all three options: effort at `medium` where it ran
higher makes it 1.26x, a fresh session every 50 turns 1.33x, and every main session on
Sonnet 1.44x, if a fifth of its work has to be redone. All of them at once, with the
fixed opening cut to 21K tokens as well, come to 1.69x, which is short of 2x. These
assume 15% of subagents' work redone and 20,000 tokens carried into each fresh session.

This page used to say 2.8x, then 1.4x. The first replay also restarted subagents,
which nobody can do, and both counted what Claude Code now does by itself
([benchmark.md](docs/benchmark.md)). The saving depends on the history, so
run `adder bench` for your own number before relying on either. In real
side-by-side sessions on short coding tasks, where most of the gain is a cheaper session model, it was 2.0x to 2.3x with every hidden test still
passing. A second trial, on newer models, is in the same place
([benchmark.md](docs/benchmark.md#measured-in-real-sessions)).

These are re-priced replays of turns that really happened, not projections.
Replayed with nothing changed, they reproduce the measured bill to +0.0%, which
shows the bookkeeping is sound and says nothing about the counterfactuals; the
counterfactuals are what [benchmark.md](docs/benchmark.md) spells out. An
earlier version of this table read 3.1x and 6.4x. That replay let a refused
read hand the model's own output to a subagent and priced each subagent at a
fraction of a cent, and both errors ran in the tool's favour.

On a Pro or Max plan you are not billed these dollars; they are what the same
tokens cost at API list price. The saving arrives as headroom instead: 99% of
the input tokens in each five-hour window here were context already read once,
so a shorter context is more work before the window closes. `adder limits`
reports your windows in tokens rather than dollars.

Every dollar here comes from one machine's history, dominated by one workload.
Your absolute numbers will differ. Subagent output is also a lower bound here:
from mid-September Claude Code stopped writing the final usage record for most
subagent messages, and `adder trace` counts how many. Run `adder savings` before you believe any
number on this page — re-checking it on your own transcripts is the entire
point of the tool.

## Start here

| You want to know | Run |
|---|---|
| Just tell me what's wrong | `adder doctor` |
| Which sessions cost the most? | `adder sessions` |
| Stop telling me and start doing it | `adder auto on --full` · `adder auto status` |
| What is this session costing me right now? | `adder live` |
| Where has all my money gone? | `adder trace` · `adder savings` |
| Do this here or delegate it, and to what? | `adder policy "<task>"` |
| What model should run it, across every vendor? | `adder pick "<task>"` |
| Which provider should serve this open model, direct or through OpenRouter? | `adder hosts <model>` |
| Did last week's change actually work? | `adder verify --since DATE` |

Run `adder` on its own for a short version of this list, `adder help <command>`
for one command's flags, and `adder help --all` for the other fifty-odd.
Reports over your history share the same window flags (`--since DATE`,
`--project NAME`, `--session ID`), and most take `--json`.

## The one idea

You don't pay for a piece of text once. You pay for it on every turn after it
appears.

When the agent writes 1,000 tokens, you're billed for writing them. Then they
join the context, so you're billed again to re-read them on turn 2. And turn 3.
Write something with 340 turns left and you pay for it 341 times.

| turns remaining | 0 | 50 | 200 | 340 | 759 |
|---|---|---|---|---|---|
| what a token really cost, Opus 5 | 1.0x | 2.0x | 5.0x | **7.8x** | 16.2x |
| on Opus 5.5, whose cache reads are half price | 1.0x | 1.5x | 3.0x | 4.4x | 8.6x |

Your usage dashboard shows you the 1.0x column. Two things follow, and they are
the whole tool: the expensive decision is rarely which model you used but what
you let into the context and how early, and a 600-turn session is not one long
session. It is the same context, re-read 600 times.

[How it works](docs/how-it-works.md) is the ten-minute version of that
argument, from the arithmetic through to what the guard and the router do with
it.

## Documentation

| | |
|---|---|
| **[Getting started](docs/getting-started.md)** | install, first run, what each report answers |
| **[How it works](docs/how-it-works.md)** | the carry math, the guard, the router, in one read |
| **[Commands](docs/commands.md)** | every command, grouped, with flags |
| [docs/](docs/README.md) | the reasoning behind every number, page by page |

## The name

A full adder has two outputs: the sum, and the carry — the bit that doesn't fit
in this column and has to be paid in the next one. Every cost tool reports the
sum. This one reports the carry, which was 5.4x the sum on a September 2026
history and 1.1x on the December one above.
It's also a snake, the entry fee for a Python project.
([naming.md](docs/naming.md))

## Contributing, security, license

`pip install -e ".[dev]"` then `make check`: ruff and pytest, exactly what CI
runs. Read [CONTRIBUTING.md](CONTRIBUTING.md) first; agents working in this repo
should read [CLAUDE.md](CLAUDE.md), the binding version of those rules. The bar
is about numbers rather than style: anything that moves a reported figure needs
the measurement behind it in the PR.

adder reads your transcripts, which contain your source code and prompts. It
writes nothing under `~/.claude/projects`, sends nothing anywhere, and holds no
credentials; [SECURITY.md](SECURITY.md) has the threat model.
[MIT](LICENSE) · [CHANGELOG.md](CHANGELOG.md)
