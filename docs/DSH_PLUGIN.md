# DeepSeek Harness (dsh) Plugin Alignment

[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`) is
DeepSeek's Cordis-based agent harness where *everything is a plugin*. Its
sanctioned seam for third-party tool capabilities is the
**`@deepseek-ai/dsh-mcp-client`** plugin: one Cordis row per external MCP
server, tools exposed to the model as `mcp__<serverName>__<tool>`.

Audio-Mind plugs in through that seam:

```text
dsh (DeepSeek planner)                          Audio-Mind repo
┌─────────────────────────┐   stdio MCP   ┌──────────────────────────────┐
│ @deepseek-ai/dsh-mcp-   │◄─────────────►│ audio_agent.integrations.dsh │
│ client  (cordis row)    │               │ .mcp_server  (aggregate)     │
└─────────────────────────┘               │   ├── sd      ┐              │
   model sees:                            │   ├── vad     │ SURE harness │
   mcp__audio_mind__sd                    │   ├── sa_asr  │ deployment   │
   mcp__audio_mind__vad                   │   ├── asr     │ units        │
   mcp__audio_mind__sa_asr                │   ├── tts     ┘ (symlinked)  │
   mcp__audio_mind__asr                   │   └── ask_audio_agent (opt.) │
   mcp__audio_mind__tts                   └──────────────────────────────┘
```

The five task categories stay separate classes (see
[SURE_HARNESS.md](./SURE_HARNESS.md)); the aggregate server just re-exposes
them behind one stdio endpoint with dsh-compatible naming, plus a
`healthcheck` tool and an optional `ask_audio_agent` tool that runs the whole
Audio-Mind agent (DeepSeek planner + LALM frontend) as a single call.

## Setup

On the machine running dsh:

```bash
export AUDIO_MIND_ROOT=/path/to/Audio-Mind        # this repo, with .venv created
./link_sure_harness.sh /path/to/sure-harness      # or export SURE_MODELS_DIR / LEGACY_SURE_EVAL_ROOT
"$AUDIO_MIND_ROOT/.venv/bin/python" -m audio_agent.harness.doctor   # sanity check
```

Then load the overlay (`--patch` goes **after** the `web` subcommand):

```bash
dsh web --patch "$AUDIO_MIND_ROOT/audio_agent/integrations/dsh/audio-mind.cordis.yml"
```

Headless one-shot:

```bash
dsh --profile headless \
  --patch "$AUDIO_MIND_ROOT/audio_agent/integrations/dsh/audio-mind.cordis.yml" \
  "Run speaker-attributed transcription on /abs/path/meeting.wav and summarize who said what."
```

Verify the composition without booting: `dsh web --dump-config`. To persist,
append the overlay's `- insert:` object into
`$DSH_HOME/profiles/web/cordis.patch.yml` (one profile) or
`$DSH_HOME/cordis.patch.yml` (all profiles — outranks the per-profile layer).
An intentionally empty patch file must contain `[]`, not be blank.

## Contract notes (dsh `99f6f02`, developer preview)

- **serverName** `audio_mind` matches dsh's `[A-Za-z0-9_-]{1,32}` rule; all
  exposed tool names keep `mcp__audio_mind__<tool>` well under the 64-char
  function-name cap. Tool discovery blocks dsh plugin activation, so the
  aggregate server responds to `tools/list` immediately (units are resolved at
  startup but only spawned on first call).
- **Env scrubbing**: dsh removes credential-shaped ambient vars and all
  `DSH_*` before spawning the child. Everything the server needs
  (`SURE_MODELS_DIR`, per-category overrides, and — for `--with-agent` —
  `DEEPSEEK_API_KEY`/`DASHSCOPE_API_KEY`) is therefore listed explicitly in
  the overlay's `config.env`. Empty-string values are treated as unset by the
  resolver.
- **Timeouts**: dsh's default per-call timeout is 60 s; the overlay raises it
  to 300 s (600 s for the `--with-agent` variant) because a unit's first call
  may load model weights.
- **Results**: audio content blocks are *not* bridged into dsh model context —
  the server returns JSON text plus `structuredContent` (surfaced natively by
  dsh's mcp-client). TTS returns a file path, not audio bytes.
- **Crash recovery**: dsh's mcp-client respawns the stdio child with
  exponential backoff (0.5 s → 30 s, 10 attempts, budget reset after a stable
  connection); the aggregate server is stateless so respawn is safe.
- dsh is pre-release with no compatibility promise — the overlay is pinned
  against commit `99f6f02`; re-verify the `dsh-mcp-client` config schema when
  updating dsh.

## Whole-agent mounting (alternative seams)

`ask_audio_agent` (the `--with-agent` variant) is the simplest way to expose
the full agent. If dsh-native subagent semantics are ever needed instead, the
sanctioned path is **`@deepseek-ai/dsh-subagent-acp`** + `dsh-tool-subagent`:
Audio-Mind would implement an ACP server (initialize / session_new / prompt
over stdio) and dsh would spawn it per delegation. ACP children are one-shot,
context-isolated, and text-only — no advantage over the MCP tool today, so it
is documented but not implemented.

## Testing

`tests/test_dsh_mcp_server.py` spawns the real server subprocess against a
fake deployment unit and exercises the exact dsh handshake (initialize →
initialized → tools/list → tools/call), including error paths and a
stdout-cleanliness regression guard:

```bash
python -m pytest tests/test_dsh_mcp_server.py -q
```
