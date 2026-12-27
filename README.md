<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/adder-logo-dark.png">
    <img src="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/adder-logo.png" alt="" width="112" height="112">
  </picture>
</p>

<h1 align="center">adder</h1>

<p align="center"><b>Cut your coding agent's bill without cutting what it gets done.</b></p>

<p align="center">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-2a78d6"></a>
  <img alt="Python 3.10 or later" src="https://img.shields.io/badge/python-3.10%2B-2a78d6">
  <img alt="No dependencies" src="https://img.shields.io/badge/dependencies-0-2a78d6">
</p>

adder finds what your agent wastes money on, prices each fix on your own history, and
hands work to a cheaper model that has to pass your tests. It reads the session logs
already on your disk, so there is no account to make and nothing to instrument.

| **2.8x cheaper** | **28 of 28 correct** | **up to 31% off** |
|---|---|---|
| 28 real coding sessions on Sonnet 5.6 with adder, against Opus 5.5 alone | Opus alone got 27 of 28 on the same tasks | a replay of 9,233 recorded sessions, from one command |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/cost-per-run-dark.svg">
    <img src="https://raw.githubusercontent.com/stephenoffer/adder/main/docs/assets/cost-per-run.svg" alt="Cost per run building a module from a spec. Opus 5.5 alone: $1.12, 8 of 9 correct. Opus 5.5 with adder's Sonnet worker: $0.47, 9 of 9 correct. Sonnet 5.6 with adder: $0.40, 9 of 9 correct." width="760">
  </picture>
</p>

Most of that 2.8x comes from the cheaper model. Knowing when a cheaper model is good enough, and
catching it when it isn't, is what adder is for.

## Try it in a minute

```bash
uv tool install git+https://github.com/stephenoffer/adder    # or: pipx install
adder doctor --since 7d
```

`doctor` lists what is costing you money, biggest first, with the fix beside each line. It changes
nothing. Or add the Claude Code plugin and ask from inside a session with `/adder:doctor`:

```bash
claude plugin marketplace add stephenoffer/adder
claude plugin install adder@adder
```

The plugin also turns on one guard, which refuses to re-read a file the context already holds
unchanged. `/adder:init` sets up the rest.

## See the bill before it arrives

Your agent re-reads the whole conversation on every turn, so a file opened early is paid for again
and again. `adder live` shows where a session is heading while you can still change it:

```
  This session: 60 turns · 101,655 tokens in context · $2.08 spent ($0.035/turn)
  Sessions that reach turn 60 typically run ~450 more turns (mean 450) → ~$17.65 total at the mean

  Context hygiene: restart — worth ~$2.56 over the ~450 turns this session is expected to have left.

  Cost of reading a file into THIS context from here:
       file size      inline   delegated   verdict
         5,000 tok  $    0.487  $    0.054   delegate
        50,000 tok  $    4.869  $    0.500   delegate
```

Opening that 50,000-token file here would cost about $4.87 by the end of the session. Having a subagent read
it and report back would cost $0.50. (Real output, shortened, from a made-up session on Opus 5.5.)

## Turn on the savings

**Use a cheaper worker that your tests check.** Opus plans, Sonnet writes the code, and the
worker can't finish while your tests fail. After three failures Opus takes over. In the chart
above this cost 2.4x less than Opus alone.

```bash
adder auto on --check "pytest -q" --worker sonnet
```

**Or cut the whole bill.** This runs subagents that name no model on Haiku, compacts sooner,
and stops you once before you pay to reload a conversation that has gone cold:

```bash
adder auto on --haiku-subagents --compact-sooner --pause-cold
```

Replayed over 9,233 recorded sessions, that takes 31% off what they would cost on today's
Claude Code if 15% of the subagents' work has to be redone, 25% if 30% does, and 17% if half does.
It counts you starting fresh each time adder stops you.

`adder auto on` shows every edit and asks before it writes. `adder auto off` takes it all back.
With `--shadow` it only records what it would have refused.

<details>
<summary><b>What each option saves, and what it costs you</b></summary>

&nbsp;

| `adder auto on`, plus | off the bill | what it trades |
|---|---|---|
| nothing | 2% | nothing |
| restarting when it says to | 15% | your attention, every few dozen turns |
| `--compact-sooner` | 5% | about three times as many compactions, and each can drop detail |
| `--pause-cold` | 5% | holds your first prompt, once, after an hour idle; counts only if you then start fresh |
| `--sonnet-subagents` | 15% | subagents that name no model run on Sonnet 5.6 |
| `--compact-sooner --pause-cold --sonnet-subagents` | 19% | all three |
| the same with `--haiku-subagents` | 31% | those subagents run on the least capable model |
| that, plus medium effort, Sonnet for main sessions, a shorter opening and a fresh session every 50 turns | 47% | four habits you change yourself |

Subagent rows assume 15% of their work is redone, except the last, which assumes 30% for subagents
and 20% for main sessions. At 30%, 15% off becomes 8% for Sonnet subagents alone, and 19% becomes 12%.

</details>

## How we measured

The 2.8x comes from real sessions: ten coding tasks with hidden tests, run in December 2026. Sonnet ran at
medium effort with adder's hooks and an instruction to be brief, which adder does not install. With 28
runs each, this shows no loss of quality we could measure, not that Sonnet is better. Opus's one miss turns
on how you read the spec.

The percentages are estimates. They re-price 539,837 recorded turns from one machine with each change
applied, so your history will differ. `adder bench` works out your own number.

Some things didn't work. Installing adder and changing nothing saves only 2%, less than the 5% our own
check asks for. A Haiku worker cost 5.4x less than Opus but got 6 of 9 right, and on many small edits it cost
1.5x *more*. Use `--worker sonnet` when a missed bug would hurt.

On a Pro or Max plan you gain room before your limit, not dollars; `adder limits` shows it in
tokens. [The benchmark](docs/benchmark.md) has every run, the method and our past mistakes.

## Ask it anything about cost

| You want to know | Run |
|---|---|
| What is costing me money, and what do I do about it? | `adder doctor` |
| What will this session cost by the end? | `adder live` |
| Which sessions cost the most? | `adder sessions` |
| Where did it all go, and what would each fix have saved? | `adder trace` · `adder savings` |
| Do this here or delegate it, and to what? | `adder policy "<task>"` |
| Which model should run it, across every vendor? | `adder pick "<task>"` |
| Who sells this open model cheapest for my session? | `adder hosts <model>` |
| Did last week's change work? | `adder verify --since DATE` |
| What would adder save me? | `adder bench` |

There are over fifty more in `adder help --all`. Most take `--json`, and they share `--since`, `--project` and `--session`.

## Works with the agent you use

| | Claude Code | Codex, Qwen Code | Gemini CLI | OpenCode, Copilot CLI, Cline, Goose, Kilo Code, Pi |
|---|---|---|---|---|
| Reports and model advice | yes | yes | yes | yes |
| Refuse a repeated read | yes | paste a snippet | paste a snippet | |
| A cheap worker your tests check | yes | paste a snippet | | |

Sessions are found with no setup. Aider, OpenTelemetry and Arize Phoenix logs work if you point adder at
the file. `adder hook --print-config codex` prints the snippet, and `adder mcp --print-config
codex` lets the agent ask adder itself.

**New: `adder work`** runs a task on the cheapest good model your installed agents can use and moves
up if your tests fail. It needs no Claude model. We haven't measured what it saves yet; `adder work --list` shows its
choices without starting anything. More in [agents.md](docs/agents.md).

## Why the bill is bigger than it looks

Text is paid for when it is written and again on every turn after. Even with the discount for re-reading,
early text costs several times its listed price:

| turns remaining | 0 | 50 | 200 | 340 | 759 |
|---|---|---|---|---|---|
| what a written token really costs, Opus 5 | 1.0x | 2.0x | 5.0x | **7.8x** | 16.2x |
| on Opus 5.5, whose cache reads are half price | 1.0x | 1.5x | 3.0x | 4.4x | 8.6x |

An adder circuit has two outputs, the sum and the carry. Usage pages show the sum. This one shows the
carry, which was 5.4x the sum on a September 2026 history and 1.1x on the December one above.
[How it works](docs/how-it-works.md) is the ten-minute version.

## Private by default

Reports run on your machine and send nothing anywhere. adder never writes under `~/.claude/projects`, needs no
API key and has no dependencies. Four commands go further, only when you run them:
`adder models refresh` downloads prices, and `adder work`, `adder trial --run` and
`adder ab --run` start an agent or a model on your account. [SECURITY.md](SECURITY.md) has the threat model.

## Learn more

[Getting started](docs/getting-started.md) · [Commands](docs/commands.md) ·
[Benchmark](docs/benchmark.md) · [All docs](docs/README.md) · [Changelog](CHANGELOG.md)

Contributions are welcome: `pip install -e ".[dev]"`, then `make check`. Start with
[CONTRIBUTING.md](CONTRIBUTING.md), or [CLAUDE.md](CLAUDE.md) if you are an agent. Anything that moves a
reported figure needs its measurement in the PR. [MIT licensed](LICENSE).
