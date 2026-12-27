# Using adder with something other than Claude Code

adder does two different jobs, and they have different reach. Reporting works
on any agent that records token counts. Enforcement needs a hook that can
refuse a tool call. Claude Code gets all of it; Codex, Gemini CLI and Qwen Code
get the one refusal that needs no estimate, a re-read of a file already in the
context.

Saying so up front is the point of this page. The alternative is what the tool
used to do: write three Claude Code hooks onto a Codex machine, print a success
message, and deliver none of the saving it had just promised.

| | works on |
|---|---|
| every report (`doctor`, `trace`, `sessions`, `savings`, `carry`, `context`, `cache`, `anomaly`, `compact`, `debt`) | any format below |
| placement advice (`policy`, `pick`, `place`, `classify`) | any, once `harness` and `ladder` are set |
| the rest of enforcement (`auto on`, the full read guard, the routing clause) | Claude Code |
| refusing a re-read (`adder hook --print-config`) | Codex, Gemini CLI, Qwen Code |
| a cheap worker your tests check (`--check`) | Claude Code; Codex and Qwen Code by pasting a setup |
| asking from inside the agent | Claude Code through the skills; anything that speaks MCP through `adder mcp` |

## Asking adder from inside the agent

In Claude Code the skills do this: `/adder:doctor` from the plugin, or
`/adder-doctor` after `adder auto on`. Everywhere else, adder runs as an MCP
server over stdio. Install it where the agent can start it, then print the
snippet for that agent and paste it into the file the first line names:

```bash
uv tool install git+https://github.com/stephenoffer/adder
adder mcp --print-config codex     # ~/.codex/config.toml
adder mcp --print-config gemini    # ~/.gemini/settings.json
adder mcp --print-config cursor    # ~/.cursor/mcp.json
adder mcp --print-config copilot   # prints `copilot mcp add ...`
```

It knows thirteen clients. Six have a command that registers a server, and there it
prints that command: `claude`, `cline`, `copilot`, `kilo`, `opencode` and `qwen`. VS Code
gets a `code --add-mcp` line. The rest get a block to paste: `codex`, `crush`, `cursor`,
`gemini`, `goose` and `zed`. Except for `claude`, those commands were run against each
client's released version in December 2026, and each registered the server. The VS Code,
Crush and Zed forms follow their documentation and have not been run.

It prints the snippet and writes nothing. `auto on` is still the only command
that edits a file you did not name, and a server able to reach it would be a
second one.

The server exposes nine tools: `doctor`, `live`, `trace`, `sessions`,
`savings`, `context`, `policy`, `pick` and `handoff`. That is every report an
agent is likely to want mid-task, and nothing that writes. Nine is also a
budget. An MCP tool definition sits in the agent's context on every turn of
every session, which is the charge `adder memory` prices, so each description
is kept to one line and the other fifty-odd reports stay one shell command
away.

Each call runs in a fresh process. Run in process, one memoised lookup, the
model your newest session ran on, would last as long as the server did, so a
server started in the morning would still price the afternoon's sessions at
the morning's model.


## Refusing re-reads on Codex, Gemini CLI and Qwen Code

```bash
adder hook --print-config codex     # ~/.codex/hooks.json
adder hook --print-config gemini    # ~/.gemini/settings.json
adder hook --print-config qwen      # ~/.qwen/settings.json
```

It prints the block to paste, and writes nothing. Once it is in place, a read
of a file the context already holds unchanged is refused, once per file. Asking
again goes through.

A file counts as held only if the result the model was given contained all of
its text. A cut or partial result does not count, and compaction clears the
memory. On Codex, adder also looks for the text in the session transcript before
refusing, because a Codex script can read a file and show the model none of it.

**Do not expect much from it on Codex.** Checked against one machine's Codex
history (8 sessions, 3,144 turns, $142), it would have refused nothing. Codex
reads files in slices: of 1,266 shell commands that only printed files, 12
printed whole ones, and none of those was a repeat. Refusing repeated slices too
would have saved about $0.34, so adder does not. Another 1,503 calls were
scripts, whose commands were not analysed. On the same history `adder savings
codex` puts shorter sessions at about $44, a modelled figure. Gemini CLI and Qwen
Code have a whole-file read tool, where a repeat is likelier; that is unmeasured.

`ADDER_GUARD_ENFORCE=shadow` records what would have been refused and refuses
nothing. `off` stops it. Three limits:

- The hook contracts come from each project's own documentation and source. The
  tests send events in those formats; this guard has not been run in a live session
  of any of the three.
- Gemini CLI does not say which agent made a call, so a file the main session
  read can be refused once to a subagent.
- A model adder has no price for is never refused anything. For one you host,
  `adder models local` supplies the price.

## A checked worker on Codex and Qwen Code

Your main model plans, a cheaper one makes the change, and it cannot finish while your
tests fail ([what that was worth on Claude](benchmark.md#harder-tasks-where-haiku-starts-to-fail)).
Run this in the project, with the command that tests it and a model your agent can use:

```bash
adder hook --print-config codex --check "pytest -q" --worker MODEL
adder hook --print-config qwen --check "pytest -q" --worker MODEL
```

It prints the hooks, the worker, and the entry that turns the check on for this project,
and writes nothing. In Qwen Code the worker can be any model you have set up there, open ones
included. The hook is the one Claude Code runs: three failed tries, then the worker has to
say it failed and your main model takes over. The entry is kept in `~/.codex/adder.json` or
`~/.qwen/adder.json`, apart from Claude Code's, so `adder auto off` does not touch it.
To end it, take out what you pasted.

`adder` has to be on the PATH your agent sees. If it is not, the hook fails and the worker
finishes unchecked. adder's 150-turn limit on the worker is Claude Code's, and is not in this setup.

**What was tested.** Codex 0.180.0 and Qwen Code 0.31.1 were run against a stand-in for a
model, on macOS. In both, the main model was told about the worker, a failing check sent the worker back
and then let it go, and a passing one let it finish the first time. No real model was used, so
whether yours chooses to hand work over, and what it saves, is unmeasured. A cheap model
can pass your tests and still be wrong.

Gemini CLI sends no event when a subagent finishes, so it cannot have this.

OpenCode takes hooks only as JavaScript plugins, which adder does not ship.

## Agents it finds on its own

Ten agents keep their transcripts in a known place, and adder looks there
without being told. If you run one of them, `adder doctor` works the same way
it does on Claude Code.

| agent | name to pass | where it looks |
|---|---|---|
| Claude Code | `claude` | `~/.claude/projects` |
| Codex CLI | `codex` | `~/.codex/sessions` |
| Gemini CLI | `gemini` | `~/.gemini/tmp` |
| OpenCode | `opencode` | `~/.local/share/opencode/opencode.db`, or `storage/message` beside it before version 1.2 |
| Qwen Code | `qwen` | `~/.qwen/projects` |
| GitHub Copilot CLI | `copilot` | `~/.copilot/session-state` |
| Cline | `cline` | `~/.cline/data`, or the extension's `tasks` folder in VS Code, Cursor, Windsurf or VSCodium |
| Goose | `goose` | `~/.local/share/goose/sessions/sessions.db` |
| Kilo Code | `kilo` | `~/.local/share/kilo/kilo.db` |
| Pi | `pi` | `~/.pi/agent/sessions` |

With nothing configured, adder reads Claude Code's directory if it holds any
sessions, and otherwise the first of the others that does. To pick one, give
its name wherever a report takes a directory:

```bash
adder trace codex
adder sessions gemini --since 7d
```

An agent's own transcript is read by `adder/core/native.py`, not the
per-record adapters below. The model and the token counts are written to
different lines, so no single line can be priced by itself. Codex also writes
each `token_count` event twice. Summing them all prices a session at about
double what it cost: on the five Codex sessions this was checked against, the
naive sum came to 1.96x to 1.99x Codex's own running total. adder counts a call
only when that running total moves, and its sum matches the total exactly.

OpenCode's database is opened read-only. Version 2 copies older sessions into
new tables and leaves the originals, so adder reads an original only when its
session was never copied. The Qwen Code reader follows that project's source and is tested on synthetic
files, not on real sessions.

OpenCode records reasoning tokens next to output tokens. Version 2 leaves them out of
the output, and later version 1 records hold a total that shows which way it was, so
there adder adds them. An older record does not say. adder bills its output count alone,
and where that is wrong it under-counts.

OpenCode and the last five were checked by running each released program against a stand-in model that
reports known token counts, and comparing. The input, the cached part and the model
matched for every call each agent recorded. What they leave out, adder cannot see:

- **Cline's command line** can save output without its reasoning tokens. A reply billed
  at 51 tokens, 20 of them reasoning, was saved as 31, so Cline's cost reads low.
- **Goose and OpenCode** make an extra call to name a session and do not record it.
- **Copilot CLI** before it wrote a record per call kept only a total for each session.
  A total cannot be priced as a turn. adder counts those sessions as unread and names
  them `copilot-session-total`. Goose sessions older than its usage ledger are the same,
  as `goose-earlier-total`, and so are the requests a Cline task has only a sum for, as
  `cline-summed-requests`.
- **Goose** does not record who served each call. Calls from before you changed a
  session's provider are priced as the new one.
- **Pi** saves some compactions as the sum of two calls. Their cost is right, and their
  context can read up to twice too large.
- **Copilot** bills in credits under a plan. The dollars here are what the same tokens
  cost at list price, not your Copilot bill.

Cline's extension files were checked against its source only. If you use Cline in both an
editor and a terminal, adder reads the terminal's folder; pass the other path to read it.

A forked Pi session starts with a copy of its parent's history. adder counts each call
once, in the session that made it where its files are still there.

## Other logs it reads

`adder/core/ingest.py` normalises a usage record into the same `Turn` the
Claude Code parser produces, so a foreign log gets the same carry analysis and
the same reports.

| format | recognised by | example source |
|---|---|---|
| `claude-code` | `type: assistant` with a `message.usage` | `~/.claude/projects/**.jsonl` |
| `anthropic-api` | `type: message` plus `usage` and `model` | an agent built on the Anthropic SDK |
| `openai-chat` | `usage.prompt_tokens` | Chat Completions; Aider |
| `openai-responses` | `usage.input_tokens` with no Anthropic cache field | the Responses API |
| `gemini` | `usageMetadata` | the Gemini API |
| `otel` | any `gen_ai.usage.*` or `ai.usage.*` attribute | an OpenTelemetry collector's file, or the Vercel AI SDK |
| `openinference` | any `llm.token_count.*` attribute | Arize Phoenix, and OpenInference instrumentation |
| `litellm` | `call_type` plus `prompt_tokens` | LiteLLM's spend log (`/spend/logs`) or a logging callback |
| `langfuse` | `usageDetails` / `usage_details` | Langfuse observations, from the API or an export |
| `helicone` | `prompt_cache_read_tokens` | Helicone's request API |
| `generic` | bare `input_tokens` / `output_tokens` | a loop you wrote |

The three tools count differently, and each reader follows that tool's own source
or docs. LiteLLM puts cached tokens inside the prompt total for every provider,
Claude included. Langfuse and Helicone take the cached part out of the input, and
the reasoning out of the output. These readers were checked against published
schemas and synthetic rows, not against anybody's live export.

OpenTelemetry's convention now counts cached tokens inside the input and names them
`gen_ai.usage.cache_read.input_tokens`. adder used to know only the older name, so it
priced a cached prefix in a current trace as fresh input. It reads both. A span for a
whole agent run repeats the counts of the calls under it, so adder counts the calls and
leaves that span out. If a trace has only such a total in the file, it is reported
unpriced as `trace-totals-only`. Spans from the Vercel AI SDK and from OpenInference's OpenAI
instrumentation were checked against known counts.

A LiteLLM row whose spend log has no `metadata.usage_object` does not say how
much was cached, so all of it is priced as fresh input, which overstates it.

Point a report at the file or directory and it reads whatever is there:

```bash
adder trace ~/logs/agent.jsonl --by model
```

`adder doctor` counts the files it read of each shape in its `formats` check,
and names any it could not read at all. Check that line before trusting
anything else on the page, because a mis-read is silent:
the adapters disagree about whether the cached prefix is counted inside the
input total, and reading an OpenAI record with Anthropic's convention roughly
doubles the input side while every number still looks plausible.

A directory adder cannot parse reports that fact rather than reporting zero.
"No priced turns" and "there are eleven files here and none of them carry a
token count" are different problems, and only one of them is fixed by waiting.

## Tell it what is driving

If adder is reading one agent's own directory (it found it by itself, you set
`root` to it, or you named the agent on the command line, as in `adder doctor
codex`), the harness follows: a Codex root means `codex` unless you say
otherwise. `adder config harness` prints `derived from root` when that
happened. Anywhere else, set it:

```bash
export ADDER_HARNESS=codex            # or gemini-cli, qwen-code, opencode, copilot-cli, cline, goose, kilo-code, pi, aider, openhands, custom
```

or, to keep it, the `harness` key in `~/.claude/adder.json` for the machine or
`.adder.json` for one repository. `adder config --init` prints a template and
`adder config harness` shows what is in effect and where it came from. There is
no command that writes a setting for you: `adder auto on` is the only thing in
the tool that edits a file you did not name, and it stays that way.

This is not cosmetic. Some harnesses pin the main conversation to one vendor:
under Claude Code the session is a Claude model, under Codex an OpenAI one.
Left at the default, `adder policy` on a Codex machine offers Claude models as
main-session candidates and refuses OpenAI ones, which is exactly backwards.
`adder doctor` flags the mismatch when the logs it just read disagree with the
setting.

| harness | main session | subagents | `auto on` installs hooks |
|---|---|---|---|
| `claude-code` | Anthropic, or any model when `ANTHROPIC_BASE_URL` is OpenRouter | yes | yes |
| `codex` | OpenAI | yes | no, see above |
| `gemini-cli` | Google | yes | no, see above |
| `qwen-code` | any | yes | no, see above |
| `aider` | any | no | no |
| `openhands` | any | yes | no |
| `opencode` | any | yes | no |
| `copilot-cli` | any model Copilot offers | yes | no |
| `cline` | any | yes | no |
| `goose` | any | yes | no |
| `kilo-code` | any | yes | no |
| `pi` | any | no, unless an extension adds them | no |
| `custom` | any | yes | no |

## The model and the ladder are read, not configured

You do not tell adder which model you run. The `model` setting, when unset, is
the model your newest session under `root` ran on. adder reads it from the end
of the newest few transcripts, skipping subagent files, once per command.
`adder config model` prints `your newest session` as its source when that is
where the answer came from.

The dispatch ladder follows from that. The shipped ladder is Claude, because
that is what the measurements were taken on, and a harness pinned to another
vendor cannot dispatch to any rung of it. So on Codex or Gemini CLI, with no
`ladder` set, adder derives one from the model catalog:

| rung | model |
|---|---|
| T2, T3 | the model your sessions run, or that vendor's best-rated model if they run another vendor's |
| T1 | the best-rated model from that vendor with input under $3.50/Mtok that is cheaper than T2 |
| T0 | the same under $1.50/Mtok, cheaper than T1 |

Each rung only ever gets cheaper going down, and a rung with nothing cheaper
below it repeats the one above. The price bands are the ones `adder models
ladder` reports against. `adder doctor` prints the ladder in effect and says
when adder chose it.

A harness that takes any vendor's model gets its ladder from the model in use:
DeepSeek rungs for someone running DeepSeek. When that model is written as a
gateway id, such as `deepseek/deepseek-v4-pro`, the rungs come from every vendor.

Ratings come from public arenas, not from your workload, so a derived ladder
is a starting point. Override any rung and the rest stay on the vendor:

```bash
export ADDER_LADDER=T0=gpt-5-nano
```

Effort levels follow the model rather than the ladder: OpenAI stops at
`high`, so a T3 rung on an OpenAI model is dispatched without the `xhigh`
Anthropic would have taken.

A harness adder has never heard of is describable without a code change:

```bash
cat > harnesses.json <<'JSON'
{"harnesses": {"myagent": {"main_session_org": "openai", "supports_hooks": true}}}
JSON
export ADDER_HARNESSES=harnesses.json
export ADDER_HARNESS=myagent
```

`supports_hooks` is what `adder auto on` checks before it writes anything. It
defaults to false for anything undescribed, because installing a hook that
cannot fire is worse than declining to install one: the reports keep working
and read as proof that enforcement is on.

## What you give up without the guard

The measured 1.1x in [benchmark.md](benchmark.md) is activation: the guard
refusing reads that admit nothing new, plus the routing clause. None of that is
available without a pre-tool-call hook, so there adder is a measurement tool
that makes recommendations, and acting on them is yours. The re-read
refusals do not change that on Codex: on the history below they were worth
nothing. On Gemini CLI and Qwen Code they are not measured.

That is not nothing. `adder savings` on the same history attributes $5,840 of a
$7,888 bill to context already paid for once, and the three largest levers in
[levers.md](levers.md) are all things a person does rather than things a hook
does: session length, effort, compaction. The honest split is that the levers
adder can pull for you are Claude Code only, and the larger ones were always
yours.

## Pricing follows the provider, not the harness

A hosted endpoint with no prompt cache re-reads your prefix at full input rate
rather than a tenth of it, which makes the carry multiple roughly ten times
larger and moves the break-even from turn 50 to almost immediately.
[providers.md](providers.md) has the table; `adder debt --model <id>` prices
whichever model you name.
