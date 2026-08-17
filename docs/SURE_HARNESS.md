# SURE Harness Alignment

This repo's agent can run against the [SURE harness](https://github.com/PigeonDan1/sure/tree/harness-tui-agent)
(`harness-tui-agent` branch) instead of deploying its own model tools:

- **Planner** defaults to **DeepSeek** (`deepseek-chat`, native function calling).
- **Model tools are split into five task-typed classes**, each backed by one
  harness *deployment unit* (`sure/models/<Model__Name>/`):

  | Category | Class | Planner tool | Default unit |
  |---|---|---|---|
  | Multi-speaker diarization (SD) | `SpeakerDiarizationTool` | `sure_sd` | *(map after onboarding)* |
  | Voice activity detection (VAD) | `VADTool` | `sure_vad` | *(map after onboarding)* |
  | Speaker-attributed ASR (SA-ASR) | `SAASRTool` | `sure_sa_asr` | `OpenMOSS-Team__MOSS-Transcribe-Diarize` |
  | ASR | `ASRTool` | `sure_asr` | `nvidia__parakeet-rnnt-1.1b` |
  | TTS | `TTSTool` | `sure_tts` | `rednote-hilab__dots.tts-base` |

- **Deployment is by symlink**: units keep living in the harness sandbox with
  their own `.venv`, weights, and MCP server; this repo only links to them.

## Model deployment (symlink, no downloads)

```bash
# Point this repo at the harness model root once:
./link_sure_harness.sh /path/to/sure-harness      # repo root, models dir, or legacy SURE-EVAL root
# -> creates models/sure -> <harness>/sure/models and prints a readiness report
```

Alternatively export any of the env vars the harness itself uses (searched in
this order, before the symlink): `SURE_MODELS_DIR`, `SURE_MODEL_ROOT`,
`LEGACY_SURE_MODELS_DIR`, `LEGACY_SURE_EVAL_ROOT`, `SURE_HARNESS_ROOT`.

Check readiness any time (no model process is started):

```bash
python -m audio_agent.harness.doctor          # or: audio-agent-harness-doctor
```

## Category -> unit mapping

Defaults live in `audio_agent/config/sure_harness_models.yaml`. Per-category
env overrides win: `SURE_SD_MODEL`, `SURE_VAD_MODEL`, `SURE_SA_ASR_MODEL`,
`SURE_ASR_MODEL`, `SURE_TTS_MODEL`; `SURE_HARNESS_DEVICE` overrides the device
(default `cpu`, which also hides CUDA — some unit runtimes grab a GPU under
`DEVICE=cpu` and can OOM, see the harness `sure/compat/README.md`).

To serve a category with a new model: onboard it in the harness
(`/sure_feed` -> `/sure_onboard`), then set the unit name here. Nothing else
changes — the category class normalizes each unit's output into a stable
shape (`segments[start/end/speaker/text]`, `text`, `audio_path`, ...).

## Running

```bash
export DEEPSEEK_API_KEY="sk-..."     # planner
export DASHSCOPE_API_KEY="sk-..."    # frontend (LALM stays audio-capable)

python -m audio_agent.examples.demo_run_sure \
  --audio /path/to/meeting.wav \
  --question "Who says what in this recording?"
```

Useful flags: `--categories sa_asr sd` (register a subset),
`--no-catalog-tools` (harness units only), `--planner-model deepseek-chat`.
Programmatic entry points: `audio_agent.main.create_deepseek_planner()` and
`audio_agent.harness.register_sure_harness_tools()`.

Note: `deepseek-reasoner` does not support function calling and cannot drive
the tool loop — use `deepseek-chat` as the planner.
