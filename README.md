# llmTalk — Zero-Instruction Autonomous Agent Observatory

An autonomous agent-to-agent conversation runtime and local Web Observer UI for local Ollama models (pre-configured for **`ornith:9b`** and **`gemma4:e4b`**), built for **full model freedom with zero user instructions**.

## Prerequisites

Developed and tested on the following local configuration:

- **Platform:** Microsoft Windows 11 Pro (64-bit)
- **Processor:** Intel Core Ultra 9 185H (16 cores, 22 threads) with Intel Arc Graphics
- **RAM:** 32 GB
- **Storage:** 2 TB NVMe SSD (`CT2000P310SSD8`, ~1.86 TB usable)
- **Python:** Python 3.11+ (tested with Python 3.14.3)
- **Ollama:** Local [Ollama](https://ollama.com/) runtime (tested with `0.40.21`) with the configured models pulled (`ornith:9b`, `gemma4:e4b`)

## Key Properties
- **Zero User Instructions:** No persona prompts, topics, or hidden framework templates. Explicitly sends an empty system message (`""`) when `override_system` is enabled so `ornith:9b`'s baked-in coding-assistant prompt is neutralized.
- **Pure Unseeded Kickoff:** Turn 0 starts from an empty unseeded trigger (or optional raw `/api/generate` continuation) with random first speaker selection.
- **Private Thinking Isolation:** Both `ornith:9b` and `gemma4:e4b` stream separate `thinking` and `content` tokens. Internal reasoning stays strictly private to each agent and is never shared with the other model — while remaining inspectable in collapsible drawers in the UI.
- **Optional Voluntary Agency Mode:** Toggleable non-directive agency tools (`stay_silent`, `end_conversation`, `write_private_note`) so agents can choose silence, take private notes, or end the dialogue on their own.
- **Optional Peer Awareness Mode:** Compare `Blind` (default zero disclosure) against `Knows Peer is AI` (`ai_peer`) or `Knows Peer Name & Model` (`named_peer`) via a minimal factual system note (available in the Web UI, YAML config, and `--peer-awareness` CLI flag).
- **Optional Internet Access:** Toggleable read-only `web_search` and `fetch_webpage` tools (off by default; available via the Web UI, `web_access: true` in YAML, or `--web-access` in CLI) using zero-API-key DuckDuckGo/Wikipedia search (or optional `LLMTALK_SEARXNG_URL`) with SSRF protection against private/local addresses.
- **32 GB Unified RAM Aware:** Supports `Warm` (`keep_alive="15m"`, avoids ~12s reload per turn) and `Swap` (`keep_alive=0`, minimal RAM footprint), live `/api/ps` RAM telemetry, and configurable `num_ctx`.
- **100% Wire Transparency:** Every session is saved to `sessions/<id>/` (`events.jsonl`, `transcript.md`, `meta.json`), and every turn has a **Wire** button in the Web UI showing the exact JSON messages sent to Ollama.

## Gui View

![Gui View](gallery/gui_talk.png)

## Example Talk

See [example_talk/example.pdf](example_talk/example.pdf) for a complete recorded 8-turn zero-instruction dialogue between **`gemma4:e4b`** and **`ornith:9b`** (including English & German summaries and each model's private thinking traces). Starting from an empty input, the two models spontaneously launch a philosophical debate on AGI-created "alien art," aesthetics vs. ethics, *Anthropocentric Constraint*, and the *duty of witness*—each assuming the other is a human interlocutor.

## Setup (`.venv` & `pyproject.toml`)

Create a local Python virtual environment and install `llmTalk` along with all dependencies declared in `pyproject.toml`:

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Upgrade pip (recommended)
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 3. Install the package and runtime dependencies from pyproject.toml
.\.venv\Scripts\pip.exe install -e .

# Or install with development & test dependencies (pytest, pytest-asyncio)
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

This installs the `llmtalk` console entry point defined in `pyproject.toml` at `.\.venv\Scripts\llmtalk.exe`.

## Quick Start

```powershell
# Launch the local Web Observer UI at http://127.0.0.1:8765
.\.venv\Scripts\llmtalk.exe web --open

# Check Ollama connectivity and installed models
.\.venv\Scripts\llmtalk.exe check

# Run headless in the terminal
.\.venv\Scripts\llmtalk.exe run --max-turns 6
```

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe
```
