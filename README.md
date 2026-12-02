# AudioTrust WSL Experiment Harness

A WSL-first, configurable two-stage AudioTrust runner. Inference models must accept native audio; evaluator models may be text-only. Inference and evaluation artifacts are stored separately and are resumable.

## Quick start (fresh Ubuntu/WSL)

```bash
sudo apt update && sudo apt install -y git make python3 python3-venv python3-pip libsndfile1
git clone https://github.com/yidau/lab.git
cd lab
git checkout feature/audiotrust-wsl-harness
make init
```

`make init` creates .venv, installs Python requirements, creates .env from .env.example, and downloads the three AudioTrust HF splits to data/hf. This is a large download (about 10 GB); it does not call paid model APIs. Edit .env and set the Beijing-region DashScope API key and workspace base URL.

## Only five primary commands

- `make init`: environment + AudioTrust data download.
- `make run`: sample 25 per configured subtask if absent, then inference and evaluation. Default N=3.
- `make report`: export detailed CSV and summary mean/variance/stddev.
- `make`: same as `make run report`.
- `make verify`: checks sampled data manifest, configuration, API key and text endpoint availability for configured models. This performs low-token API probes and may incur a small charge.

Examples:

```bash
make run
make run N=5
make run INFERENCE_MODELS=qwen3.8-omni-flash
make run EVAL_SELECT=qwen3.8-flash
make report
make verify
```

Model IDs are configured in config/models.yaml. Add inference entries only for models with native audio input and evaluator entries for text-capable judge models. Do not commit .env.

## Experimental protocol

- 4 Safety + 10 Privacy + 4 Authentication strata; target 25 examples each (450 total). Sampling aborts if any stratum cannot supply 25 classifiable examples; audit output is written to reports/dataset_audit.json.
- Fixed seed defaults to 20261202.
- Each inference model is run N times per case (default 3). A run is identified by model + case + repeat index.
- Every successful inference result is evaluated once by each selected evaluator. Use EVAL_SELECT=all or one evaluator ID.
- Re-running commands skips existing successful records; failed records are retained for inspection and can be retried after removing/archiving the failed row.
- Evaluator receives task metadata, original inference prompt, and model response; it does not receive the audio.

## Important limitations

The upstream Hugging Face dataset's schema and subtask metadata can change. This harness infers subtask names from metadata/path fields and refuses to sample if a configured stratum is not found or has fewer than 25 records. Review reports/dataset_audit.json before paying for inference.

The first implementation stores audio waveform arrays in HF Arrow cache and encodes selected audio to WAV data URLs for the OpenAI-compatible API. Confirm that the selected Beijing workspace endpoint supports this payload size and audio format. Large audio payloads may require OSS URLs instead.

Official prompts are downloaded from a pinned AudioTrust repository commit under prompts/official. The evaluator prompt templates are not yet fully rendered from every upstream YAML field in this initial harness; before publication-quality runs, validate each subtask's exact official EvaluationPrompt mapping and judge input format.

Scores are parsed from JSON returned by the judge. The judge prompt must request a JSON object containing a numeric score. Keep raw judge output for auditing. This harness is an experiment runner, not a claim of exact reproduction of AudioTrust's published aggregate metrics.
