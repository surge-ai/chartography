# Chartography Benchmark Tasks

Chartography is a benchmark for professional visual reasoning: reading the charts that professionals stake decisions on, the way they're read on the job. Each task pairs a real chart image with an expert-written question and golden answer, spanning STEM (including five engineering subfields), Finance / Investing, Manufacturing / Supply Chain, and Healthcare.

### What it tests

Chartography uses domain-native formats rather than standard bar and line charts: Kaplan-Meier curves, candlesticks, contour maps, Sankeys, Bode plots, and more. The questions mirror real professional reads, such as pulling a design wind speed off a contour map or reading a child's height percentile off a growth chart. Answering requires genuinely working the figure, from estimating values against sparsely labeled axes to tracing overlapping flows, using nothing beyond the chart and domain knowledge.

### Why it's hard

Every task was written by someone who reads these charts for a living, with an explicit walkthrough of the calculation path, then independently verified by three additional experts. Golden answers carry expert-set acceptable ranges calibrated to the precision readable in each chart, so grading rewards genuine chart reading rather than lucky rounding. During curation, all 100 tasks defeated at least one of two frontier models. No frontier model scores above 45%.

Read more in the [blog post](https://surgehq.ai/blog/chartography) and see how models perform on the [leaderboard](https://surgehq.ai/benchmarks/chartography).

Built by the [Surge AI](https://www.surgehq.ai) evals team. To evaluate your models on Chartography or build expert-grade benchmarks in your own domains, contact [benchmarks@surgehq.ai](mailto:benchmarks@surgehq.ai).

A sample of the dataset is published on [Hugging Face](https://huggingface.co/datasets/surgeai/Chartography-v1.1). This repo includes two sample tasks: `stem_civil_environmental_engineering_379cb4d1` and `healthcare_20b800b0`. Tasks use [Harbor](https://harborframework.com/) format. The harness runs models through the [OpenHands SDK](https://github.com/OpenHands/software-agent-sdk).

## Layout

- `agent-harness/` — the agent loop used to complete trials.
- `harbor-agents/` — the Harbor adapter that installs and runs the agent in each task sandbox.
- `tasks/` — the two sample Harbor task directories; add further Chartography tasks here. Each contains `task.toml`, `instruction.md`, `environment/` (the task image and chart), and `tests/` (golden answer and verifier).
- `pyproject.toml` + `uv.lock` — host-side environment. Pins `harbor` and pulls in the two packages above as path dependencies.

## Task environment

Each task runs in a Linux container with its chart image in `/app`. The image provides a chart-reading toolset: Tesseract OCR and the Python packages `Pillow`, `numpy`, `scipy`, `opencv-python-headless`, `pytesseract`, and `PyMuPDF`, for image inspection, cropping, OCR, and calculations or interpolation from chart values.

The agent has terminal, file-editor, and task-tracker tools. The file editor displays images, so the model needs vision input. Check it before each new model (step 3 below).

## Prerequisites

- [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.
- Docker with Linux containers, or another Harbor environment that supports agent-phase network allowlists. See the network requirements below.
- API credentials for the model under test and the autograder.

## Running the benchmark

Run the commands below from this directory. Install the pinned Harbor version and the harness packages:

```bash
uv sync --locked
```

### 1. Identify the API hosts your agent needs

During task execution, network access is restricted to explicitly allowed model API hosts. Browsing and package downloads are blocked. Harness setup and grading retain network access.

Tasks start with an empty `[agent].allowed_hosts` allowlist in `task.toml`. Set the hostname of your model endpoint, without a URL scheme or path:

```bash
LLM_HOST=api.provider.com
```

The run commands below add this host with `--allow-agent-host`. Repeat the flag for multiple API hosts. When using a proxy, allow the proxy's hostname.

Local Docker requires Linux containers and Docker-host support for nftables.

### 2. Configure credentials

Set the autograder's credentials:

```bash
export GEMINI_API_KEY=...
```

Also export the credentials for the model under test if it uses a different provider (for example, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`). `.env.example` lists the supported variables.

### 3. Check vision input

The model sees the chart only if the harness treats it as vision-capable, which it decides from its bundled LiteLLM registry. Otherwise the file editor still replies `Image file ... read successfully. Displaying image content.`, but the image is dropped from the model's requests, and the model answers without seeing the chart. Check the model's `-m` value (or its `model_canonical_name`):

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True uv run --locked --project agent-harness python -c '
import sys
from openhands.sdk import LLM
from agent_harness.openhands_patches import install_model_capabilities
install_model_capabilities()
print(LLM(model=sys.argv[1]).vision_is_active())' "<litellm-model>" 2>/dev/null
```

If it prints `False` and the model accepts images, add `--ak 'capability_overrides={"supports_vision": true}'` to the run commands below. Don't set it for a text-only model, whose API may reject requests that contain images. For a model id containing `deepseek` or `glm`, also add `--ak force_string_serializer=false`; the SDK sends those ids plain-string messages, which drop images even when vision is on.

### 4. Run the tasks

Each task's instruction tells the model to save its final answer to `answer.md`. Pass the `--extra-instruction` shown below so the model knows where the chart is. Harbor appends it to the task instruction at runtime.

Also keep `--ak environment_inventory=false`, so the system prompt carries no inventory of the task image.

Start with one task to check image builds, agent execution, and grading, replacing `<litellm-model>` with the model ID:

```bash
uv run --locked harbor run \
  -p ./tasks/stem_civil_environmental_engineering_379cb4d1 \
  -a harbor_agents:HarborInstalledAgent \
  -m "<litellm-model>" \
  --allow-agent-host "$LLM_HOST" \
  --ak environment_inventory=false \
  -k 1 \
  --extra-instruction 'Note that attachments can be found in /app.' \
  --ve GEMINI_API_KEY="$GEMINI_API_KEY"
```

Then run all tasks with **10 attempts per task**:

```bash
uv run --locked harbor run \
  -p ./tasks \
  -a harbor_agents:HarborInstalledAgent \
  -m "<litellm-model>" \
  --allow-agent-host "$LLM_HOST" \
  --ak environment_inventory=false \
  -k 10 \
  --max-retries 3 --retry-include ApiRateLimitError \
  --extra-instruction 'Note that attachments can be found in /app.' \
  --ve GEMINI_API_KEY="$GEMINI_API_KEY"
```

## Results

By default, Harbor saves each run to `jobs/<job-name>/` relative to the directory where you run the command. Each trial has its own subdirectory:

- `<trial>/result.json` — the trial's reward, status, and any exception details.
- `<trial>/agent/trajectory.json` — the agent's recorded trajectory.
- `<trial>/agent/run-openhands.log` — the agent runner's output.
- `<trial>/verifier/reward-details.json` — the judge's verdict and rationale.
- `<trial>/verifier/` — other grading output and verifier logs.

## Configuration options

- **Model** — `-m` takes a litellm model id, e.g. `anthropic/claude-opus-5-5`. Its provider key is read from your environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`) and forwarded into the agent container. Supported endpoint overrides are `ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`, and `GEMINI_API_BASE`.
- **Judge model** — `gemini/gemini-3.5-flash`, the default in each task's `tests/judge.toml`. Override it with `--ve REWARDKIT_JUDGE=<litellm-model>`. Its credentials come from the `--ve` flags.
- **Reasoning effort** — `--ak reasoning_effort=<level>` (e.g. `high`); levels are model-dependent.
- **Vision input** — `--ak 'capability_overrides={"supports_vision": true}'` sends the chart to a model that the bundled LiteLLM registry doesn't mark as vision-capable. See step 3.
- **Attempts per task** — `-k`. Use 10 attempts per task.
- **Using an LLM proxy** — point the base-URL vars at the proxy: `OPENAI_BASE_URL`/`ANTHROPIC_BASE_URL` etc. for the model under test, and `--ve GEMINI_API_BASE=<proxy-url>` for the Gemini judge. **Important**: if the proxy serves the model under an alias, add `--ak model_canonical_name=<real-model-id>` so capability lookup still works.
- **Endpoint mode (Chat Completions vs Responses)** — `--ak api_mode=chat` or `--ak api_mode=responses`. The default (`auto`) resolves from model metadata; override it for proxy aliases or newly released models.
- **Streaming** — native Gemini routes stream by default; `--ak stream=false` turns it off.

## Grading

The model saves its final answer, and only the answer, to `/app/answer.md`. The verifier sends that file to Gemini 3.5 Flash through rewardkit's LLM judge, with a single binary criterion in `tests/judge.toml`.

The criterion holds the judge prompt, with the task's question filled in and the golden answer appended. It uses the model's last stated answer, applies acceptable ranges inclusively, requires exact category sets, grades multi-part answers all-or-nothing, and handles "cannot be determined". The judge answers "yes"/"no" with a `reasoning` field. It sees only `answer.md`, not the agent's messages or other files.

Grading dependencies are pinned to `harbor-rewardkit` `0.1.7`.

The scoring convention:

1. A trial's reward is `verifier_result.rewards.reward` in its `result.json`: 1 for a correct answer, 0 otherwise.
2. A task's score is its mean reward over its 10 attempts. Trials that errored (`exception_info` set) count as 0.
3. The benchmark score (accuracy) is the unweighted mean over task scores. A domain's score is the unweighted mean over that domain's task scores; the domain is the task ID prefix before the final hash (for example, `healthcare` for `healthcare_20b800b0`).

## Run settings

| Setting | Value |
| --- | --- |
| Harbor version | 0.25.0 |
| Agent phase timeout | 30 minutes |
| Agent turn limit | 200 |
| Verifier timeout | 15 minutes |
| Container resources | 2 CPUs, 4 GB RAM |
| Image build timeout | Harbor default |
| Attempts per task | 10 |
| Autograder | Gemini 3.5 Flash |

## License

Copyright 2026 Surge AI.

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) for the
full text.
