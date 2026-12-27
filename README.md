<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/adder-logo-dark.png">
    <img src="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/adder-logo.png" alt="" width="112" height="112">
  </picture>
</p>

<h1 align="center">adder</h1>

**Find out where your coding agent's money goes, then spend less of it.**

An agent re-reads its whole conversation on every turn. A file it opens on turn 20
is billed again on turn 21, on turn 22, and on every turn until the session ends.
Your usage page shows the total and not the cause.

adder reads the session logs your agent already keeps on disk and tells you what each
habit costs, in dollars, biggest first. On Claude Code it can also act: refuse a
repeated read, warn you when a fresh session is cheaper, and send delegated work to a
cheaper model.

```
$ adder live

  This session: 60 turns · 101,655 tokens in context · $2.08 spent ($0.035/turn)
  Sessions that reach turn 60 typically run ~450 more turns (mean 450) → ~$17.65 total at the mean

  Context hygiene: restart — worth ~$2.56 over the ~450 turns this session is expected to have left.

  Cost of reading a file into THIS context from here:
       file size      inline   delegated   verdict
         5,000 tok  $    0.487  $    0.054   delegate
        50,000 tok  $    4.869  $    0.500   delegate
```

That is real output, shortened, from a made-up session on Opus 5.5. The bill so far is $2.08. The
session is heading for about $18, and one 50,000-token file would add almost $5 to it.

## Install

As a Claude Code plugin:

```bash
claude plugin marketplace add stephenoffer/adder
claude plugin install adder@adder
```

You get `/adder:doctor`, `/adder:context`, `/adder:route` and a guard that refuses one
thing: re-reading a file the context already holds unchanged. Run `/adder:init` once to
choose the rest.

As a command line tool, for Claude Code or any other agent:

```bash
uv tool install git+https://github.com/stephenoffer/adder    # or: pipx install
adder doctor --since 7d                                      # what is costing you money
```

`adder doctor` changes nothing. When you want adder to act, `adder auto on` prints every
edit and asks before it writes, and `adder auto off` takes it back. To watch first,
`adder auto on --shadow` records what it would have refused and refuses nothing.

It needs Python 3.10 or later and has no dependencies, account or API key. Reports never call a model or open a
connection. The commands that do are ones you run for it: `adder models refresh` downloads
prices, and `adder work`, `adder trial --run` and `adder ab --run` start an agent or a model on your account.

[Getting started](docs/getting-started.md) walks through the first run.

## Start here

| You want to know | Run |
|---|---|
| What is costing me money, and what do I do about it? | `adder doctor` |
| What will this session cost by the end? | `adder live` |
| Which sessions cost the most? | `adder sessions` |
| Where did it all go, and what would each fix have saved? | `adder trace` · `adder savings` |
| Do this here or delegate it, and to what? | `adder policy "<task>"` |
| Which model should run it, across every vendor? | `adder pick "<task>"` |
| Which provider should serve this open model? | `adder hosts <model>` |
| Can a cheaper model do the task, with my tests as the judge? | `adder work --check "pytest -q" "<task>"` |
| Did last week's change work? | `adder verify --since DATE` |
| What would adder save on my own history? | `adder bench` |

`adder help --all` lists the other fifty-odd. Reports over your history share
`--since DATE`, `--project NAME` and `--session ID`, and most take `--json`.

## What it saves

Installing adder and changing nothing else saves about 2%. The larger savings are
options you turn on, and each one trades something.

These figures replay 539,837 recorded turns from 9,233 real sessions on one machine
(December 2026). The baseline is $42,506: the same turns on today's Claude Code, which
already compacts long conversations by itself. As they ran, on older versions, they cost $50,817.

| `adder auto on`, plus | cheaper by | what it trades |
|---|---|---|
| nothing | 1.02x | nothing |
| restarting when it says to | 1.18x | your attention, every few dozen turns |
| `--compact-sooner` | 1.05x | about three times as many compactions, and each can drop detail |
| `--pause-cold` | 1.05x | holds your first prompt, once, after an hour idle; counts only if you then start fresh |
| `--sonnet-subagents` | 1.17x | subagents that name no model run on Sonnet 5.6 |
| those three options together | **1.23x** | all of it |
| the three, with `--haiku-subagents` in place of Sonnet | **1.44x** | the same, with those subagents on the least capable model |

The subagent rows assume 15% of that work has to be redone. At 30%, 1.17x becomes 1.09x,
1.23x becomes 1.14x and 1.44x becomes 1.33x. The restart row falls to 1.12x under the least favourable
assumptions tested. Installing alone also misses the 1.05x that `adder validate`
asks for before it calls adder worth it hands off, so that claim fails on this history.

**A cheap worker that your tests check.** `adder auto on --check "pytest -q" --worker sonnet`
keeps your main model planning and hands each code change to a worker on Sonnet, which
cannot finish while your tests fail. After three failures your main model takes over. We
ran real sessions that built three modules from a written specification:

| | came out right | cost per run |
|---|---|---|
| Opus 5.5 alone | 8 of 9 | $1.116 |
| Opus 5.5 with a checked Sonnet worker | 9 of 9 | $0.469, 2.4x less |
| Sonnet 5.6 alone | 9 of 9 | $0.395, 2.8x less |
| Opus 5.5 with a checked Haiku worker (the default) | 6 of 9 | $0.208, 5.4x less |

Haiku failed the third module every time while passing every test it could see, so the check
is only as good as your tests. On sixteen small edits the Haiku worker cost 1.5x *more* than Opus
alone. Nine runs each are too few to rank these, and the saving is on the work you hand
over, not on your whole bill.

Your history will give different numbers, and `adder bench` works them out. On a Pro or
Max plan the dollars are what the same tokens cost at API prices, and what you gain is room before
your limit; `adder limits` reports that in tokens. [benchmark.md](docs/benchmark.md) has the
method, the figures this page used to quote and what was wrong with them.

## How it works

You pay for a piece of text once when it is written and again on every turn that follows.
Write something with 340 turns left and you pay for it 341 times. Re-reads are discounted, and it still adds up:

| turns remaining | 0 | 50 | 200 | 340 | 759 |
|---|---|---|---|---|---|
| what a written token really costs, Opus 5 | 1.0x | 2.0x | 5.0x | **7.8x** | 16.2x |
| on Opus 5.5, whose cache reads are half price | 1.0x | 1.5x | 3.0x | 4.4x | 8.6x |

So what you let into the context, and how early, can matter more than which model you
picked. adder prices each read, delegation and restart by the turns it expects to follow, and
stays quiet when the saving would not cover the cost of acting on it.
[How it works](docs/how-it-works.md) is the ten-minute version.

## Other agents

Reports find sessions from Codex CLI, Gemini CLI, Qwen Code, OpenCode, GitHub Copilot CLI,
Cline, Goose, Kilo Code and Pi with no setup; `adder trace codex` picks one. Aider, OpenTelemetry and
Arize Phoenix traces, and any log carrying token counts, work if you point adder at the file.

| | Claude Code | Codex, Qwen Code | Gemini CLI | the rest |
|---|---|---|---|---|
| reports and model advice | yes | yes | yes | yes |
| refuse a repeated read | `adder auto on` | paste a snippet | paste a snippet | no |
| a cheap worker your tests check | `--check` | paste a snippet | no | no |

`adder hook --print-config codex` prints the snippet, and `adder mcp --print-config codex`
prints one that lets an agent ask adder itself, for thirteen clients.

`adder work` is the newest part. It runs a task on the cheapest good model your installed agents
can use, moves to a better one if your tests fail, and needs no Claude model.
`adder work --list` shows the order without starting anything. What it saves has not been measured, and the
Codex and Qwen Code worker has only been run with a stand-in for the model. On the Codex history we checked, refusing repeated reads saved
nothing; the money there is in shorter sessions. [agents.md](docs/agents.md) has the details.

## Your data

Session logs contain your source code and prompts. adder never writes under
`~/.claude/projects`, sends them nowhere and holds no credentials. `adder work` and the two
trial commands start your own agent, which talks to its own provider as usual.
[SECURITY.md](SECURITY.md) has the threat model.

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | install, first run, what each report answers |
| [How it works](docs/how-it-works.md) | the arithmetic, the guard and the router in one read |
| [Commands](docs/commands.md) | every command and its flags |
| [Benchmark](docs/benchmark.md) | how the savings above were measured, and what they do not show |
| [All docs](docs/README.md) | the reasoning behind each number, page by page |

## Contributing

`pip install -e ".[dev]"`, then `make check` runs ruff and pytest as CI does. Read
[CONTRIBUTING.md](CONTRIBUTING.md) first; agents should read [CLAUDE.md](CLAUDE.md). Anything
that moves a reported figure needs the measurement behind it in the PR.

A full adder has two outputs: the sum, and the carry that has to be paid in the next column.
Most cost tools report the sum. This one reports the carry, which was 5.4x the sum on a
September 2026 history and 1.1x on the December one above ([naming.md](docs/naming.md)).

[MIT](LICENSE) · [CHANGELOG.md](CHANGELOG.md)
