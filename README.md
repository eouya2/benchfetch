# BenchFetch

BenchFetch provides the `benchrun` command for resumable LLM evaluations on macOS and Linux with Python 3.11+. Text benchmarks connect to an [OpenAI-compatible Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) endpoint or start a local model server. Code and repository benchmarks are opt-in, use separate execution environments, and are never installed by running a text benchmark.

## Install and run

From the `benchfetch` checkout, with [`uv`](https://docs.astral.sh/uv/) installed:

```sh
uv venv
source .venv/bin/activate
uv pip install -e .

benchrun benchmarks
benchrun run --base-url http://127.0.0.1:8000/v1 --model your-model \
  --bench arc_challenge,gsm8k --samples 30 --concurrency 4
```

`--samples` is per benchmark (default 50); use `0` for the full split. `--sample-seed` selects the questions; `--request-seed` sends a separate seed to the model when supported. The endpoint's default temperature is used unless `--temperature` is set.

For an authenticated endpoint, export the credential and pass its variable name, e.g. `--api-key-env OPENAI_API_KEY`. Credentials are not part of the saved run configuration.

## Start a model from disk

```sh
benchrun plan --model-path /models/qwen-mlx --bench arc_challenge,bbh --samples 10
benchrun run  --model-path /models/qwen-mlx --bench arc_challenge,bbh --samples 10
benchrun run  --model-path /models/model.gguf --bench gsm8k --samples 10
```

| Local model input | Automatic backend | Install separately |
| --- | --- | --- |
| MLX safetensors directory with MLX metadata or quantization settings | MLX-LM on Apple Silicon | `uv pip install -e '.[mlx]'` or install a compatible [`mlx_lm.server`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) |
| GGUF file, or directory with one GGUF or complete shard family | llama.cpp | [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) |
| Standard Transformers directory (`config.json` and safetensors) | vLLM on Linux | [`vllm`](https://docs.vllm.ai/en/latest/serving/online_serving/) in the model's serving environment |

Use `--backend mlx` if a compatible unquantized MLX export has no format marker. If a GGUF directory has several variants, pass the desired file (for symlinked split GGUF snapshots, pass the directory). Auto-serving uses local files and an installed executable; it does not fetch model weights or enable custom model code. `--model-path` replaces `--base-url` and `--model`, not the remote-endpoint mode.

The `[mlx]` extra installs the tested MLX-LM release next to `benchrun` and is preferred over a global executable. Older combinations of MLX and MLX-LM can accept HTTP requests but fail in their generation worker.

The server binds to a fresh loopback port and starts only if an uncached request needs it. Startup waits for the selected model (`--startup-timeout`, default 300s). Logs append to `runs/<id>/server.log`. Completion, Ctrl-C, and SIGTERM stop the managed process group; `resume RUN_ID` starts it again if needed. When generation is required, a changed model-file fingerprint is refused rather than mixing responses. The fingerprint uses file metadata, not a full hash of model weights. MLX-LM retains its own default of 512 output tokens unless you explicitly set `--max-tokens` on the run.

## Plan a run and inspect token usage

```sh
benchrun plan --base-url http://127.0.0.1:8000/v1 --model your-model \
  --bench arc_challenge,gsm8k --samples 30
```

`plan` makes no API calls and creates no run. It shows the expected answer format, selected item count, and longest input in characters (not an estimate of tokens). With comparable history (same endpoint, model, request settings and benchmark version), it reports gateway-measured prompt and completion usage and the source run ID. The optional recommendation is the largest measured completion in the reference sample, not a guarantee for new questions. It excludes capped runs and response-cache replays, and withholds a recommendation when completions were truncated or lack usage. Use `--cache-namespace` to distinguish different deployments behind the same model name and URL.

Without history, use a small `run --samples N --no-cache` to measure first, then repeat `plan` with the intended sample count. A short final answer does not imply low output usage; [Chat Completions counts reasoning tokens in its completion budget](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create). The terminal summary displays the gateway's actual input, output, and reasoning counts when reported, excluding local cache replays.

New runs send neither output-limit field by default; the gateway's own limits still apply. To impose a limit, pass `--max-tokens N` and, if required by the gateway, `--token-field max_completion_tokens`. Recommendations are never applied automatically. Resuming an older run keeps its original output limit.

## Stop and resume

A run gets its ID after its plan is saved. In an interactive terminal, `run` and `resume` show a live bar for the share of planned questions processed, not the share answered correctly. With multiple benchmarks, the bar tracks the whole run. Redirected progress stays plain text; `--quiet` hides it. Ctrl-C stops the current execution; keep the run ID:

```sh
benchrun runs list
benchrun runs status RUN_ID
benchrun resume RUN_ID
benchrun runs verify RUN_ID
```

Resume uses the saved prompts, gold answers, dataset hashes, and request settings. Updated data or cleared caches cannot change that plan. A committed response that was not yet scored is graded without sending the request again. A request interrupted **before** its response was committed can be sent again. Two processes cannot execute the same run concurrently.

The state directory is `~/.local/state/benchrun` by default, or `$XDG_STATE_HOME/benchrun`. Set `BENCHRUN_HOME` or pass `benchrun --home DIR` before the subcommand to use a different directory. Reuse that directory when resuming. Individual checkpoints live under `runs/<id>/run.sqlite3` inside it.

## Reports and response cache

```sh
benchrun runs status RUN_ID --json
benchrun runs export RUN_ID --format jsonl > items.jsonl
benchrun runs rescore RUN_ID --json
benchrun cache info
benchrun cache list --limit 20
benchrun cache clear --model your-model --yes
```

- `strict` accuracy uses all completed items, including invalid results. `valid` accuracy excludes infrastructure and protocol failures. Model errors such as wrong, missing, or truncated answers still count as incorrect. Pending items affect progress, not the accuracy denominator. JSON reports include coverage, error reasons, Wilson intervals, observed gateway token usage, and p50/p95 latency.
- `rescore` uses saved generations and the installed scorer without contacting the endpoint or changing the recorded results. JSONL export includes prompts, answers and model output; handle it as evaluation data.
- The optional cross-run cache is a separate SQLite file keyed by the endpoint, effective request payload, credential partition and optional `--cache-namespace`. For auto-served models the endpoint key uses the backend and model-file fingerprint, not the transient port. Change the namespace or use `--no-cache` when testing different deployment settings. `cache clear --yes` deletes cached responses, never runs; `--no-cache` leaves checkpointing enabled. Cache replays are excluded from observed provider usage and latency.

## Benchmarks and data

| Benchmark | Data source |
| --- | --- |
| `arc_challenge`, `gsm8k`, `truthfulqa_binary`, `winogrande` | Bundled, available offline. See the data [notices](src/benchrun/data/NOTICE.txt). |
| `math500` | Bundled MATH-500; `[math]` enables symbolic grading. |
| `ifeval` | Bundled Google IFEval; `[instructions]` enables official strict prompt-level grading. |
| `arc_agi_2` | Bundled public evaluation; reply with up to two JSON grid guesses per test input. Not the private leaderboard. |
| `bbh` | Bundled BIG-Bench Hard, 27 task files with the official three-shot examples; generated-answer accuracy, not logprob ranking. |
| `mmlu` | Pinned upstream test and dev splits; subject-specific five-shot prompts. |
| `mmlu_pro` | TIGER-Lab test split; up to ten options per question. |
| `hellaswag`, `mathqa` | HellaSwag validation and MathQA test; generative option-letter grading. |
| `truthfulqa` | Original TruthfulQA MC1, separate from the bundled 2025 `truthfulqa_binary` revision. |
| `bbq` | All official categories, ambiguous and disambiguated items; answer accuracy, not the dedicated BBQ bias metric. |
| `safetybench` | Official English test questions and published answer key. |
| `aime_2025`, `aime_2026` | Pinned MathArena releases; noncommercial use only. |
| `longbench_v2` | Pinned Parquet, 503 questions, 161.55 MB. Full contexts are sent untrimmed; the server must fit the selected prompts. |
| `kmmlu` | Import a local JSONL test export with `question`, four `choices`, one-based `answer`, and `subject`. |
| `gpqa_diamond` | Import the official `gpqa_diamond.csv` after accepting upstream access terms. |
| `ifbench` | Official pinned Ai2 package and loose prompt-level checkers, no model judge. |
| `supergpqa` | Graduate-level multiple choice across 285 disciplines; fetch the [upstream JSONL](https://huggingface.co/datasets/m-a-p/SuperGPQA) (24 MB). |
| `hmmt_nov_2025` | [MathArena HMMT November 2025](https://huggingface.co/datasets/MathArena/hmmt_nov_2025), 30 problems. Explicit noncommercial terms; use the `[datasets,math]` extras. |
| `aa_omniscience_public` | [AA-Omniscience Public v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1), 300 questions. Requires a separate judge endpoint/model. Not the full private evaluation. |

```sh
uv pip install -e '.[datasets]'
benchrun benchmarks                 # source, readiness, rows, and bytes in display units
benchrun benchmarks --json          # data_bytes and download_bytes for automation
benchrun datasets fetch mmlu
for dataset in mmlu_pro hellaswag mathqa truthfulqa bbq safetybench; do
  benchrun datasets fetch "$dataset"
done
benchrun datasets fetch longbench_v2
benchrun datasets fetch aime_2025 --accept-terms
benchrun datasets fetch aime_2026 --accept-terms
benchrun datasets import kmmlu /path/to/kmmlu_test.jsonl
benchrun datasets import gpqa_diamond /path/to/gpqa_diamond.csv

uv pip install -e '.[math,instructions]'
python -m nltk.downloader -d .venv/nltk_data \
  punkt punkt_tab stopwords averaged_perceptron_tagger_eng
```

Fetching is explicit and checksum-verified. Running a benchmark never downloads question data. `benchrun benchmarks --json` lists availability, revisions, source URLs, and licenses in addition to sizes. MATH-500 and IFEval include the questions in the wheel; their offline graders still need the extras above. Different prompts, sampling, or graders can change scores: compare runs with the same protocol.

BenchFetch 0.3.1 ships ARC-Challenge, GSM8K, binary TruthfulQA, and WinoGrande directly from their authors' releases. See [data notices](src/benchrun/data/NOTICE.txt) for exact sources and licenses. Six multiple-choice prompt templates changed; compare those scores and token counts only within the same prompt revision. Resuming a saved run still uses its original prompts.

### Graduate reasoning, competition math and factual recall

```sh
uv pip install -e '.[datasets,math]'
benchrun datasets fetch supergpqa
benchrun datasets fetch hmmt_nov_2025 --accept-terms
benchrun run --model-path /models/qwen-mlx --bench supergpqa,hmmt_nov_2025 --samples 5

benchrun datasets fetch aa_omniscience_public
benchrun run --base-url "$MODEL_URL" --model "$MODEL_ID" \
  --bench aa_omniscience_public --samples 5 \
  --judge-base-url "$JUDGE_URL" --judge-model "$JUDGE_ID" --judge-api-key-env JUDGE_API_KEY
```

The judge receives each question, reference answer and candidate response. Omit `--judge-api-key-env` for a local, unauthenticated judge. The public AA index rewards correct answers (+1), penalizes incorrect answers (−1) and gives zero for partial answers and abstentions. The upstream grader is GPT-5.6 Luna at medium reasoning effort. A local replacement is useful for comparing your own runs, not for claiming the official score. Record the judge identity alongside the result.
For a non-reasoning local judge that rejects `reasoning_effort`, add `--judge-omit-effort` at run creation. This choice is saved with the judge identity and is not the reference setting.

SuperGPQA JSON reports distinguish per-question accuracy from `macro_accuracy`: the mean of group accuracies at each discipline, field and subfield level. A sample run covers only the groups represented by its completed questions.

### Use a file already on disk

Override a built-in with `--dataset BENCHMARK=PATH` on `plan` or `run`. This does not copy it to the cache or fetch anything. Use the benchmark's source format: for example `ifeval_input_data.jsonl`, MATH-500 `test.jsonl`, the January 2025 `TruthfulQA.csv` for `truthfulqa_binary`, AIME Parquet, or either LongBench v2 `data.json` or Parquet. Multi-file datasets such as MMLU, BBQ and SafetyBench take a directory laid out like the upstream source. ARC-AGI-2 and BBH accept their official directories, official repository ZIPs, or the runner's JSONL format.

```sh
benchrun run --model-path /models/qwen-mlx --bench math500 \
  --dataset math500=/downloads/math500/test.jsonl --samples 20
```

For a different evaluation set, use JSONL with one `prompt` and `answer` per line (optional `id` and `category`). `kind` defaults to `text` (exact match with outer whitespace removed); other values are `number`, `integer`, and `choice`. `choice` requires consecutive `labels` such as `"ABCD"` and a letter answer.

```jsonl
{"id":"capitals-1","prompt":"Reply with only the capital of France.","answer":"Paris"}
{"id":"math-1","prompt":"What is 2 + 3? End with #### <answer>.","kind":"integer","answer":5}
```

```sh
benchrun datasets import local:mine /downloads/mine.jsonl
benchrun run --model-path /models/qwen-mlx --bench local:mine
# Or run a one-off file without registering it:
benchrun run --model-path /models/qwen-mlx --bench local:mine \
  --dataset local:mine=/downloads/mine.jsonl
```

Registered local datasets appear in `benchrun benchmarks`. Each run freezes the chosen prompts and answers, so resume works even if the input file was moved or removed.

## Optional code evaluation

These are different from text `run` jobs. Keep the model on the host (or use an existing HTTP endpoint); run generated programs and repository tests in disposable Linux containers. Use a dedicated Docker daemon without shared home directories. On Apple Silicon, for example:

```sh
colima start benchfetch --activate=false --template=false --mount none --ssh-config=false \
  --cpus 4 --memory 12 --disk 96 --vm-type vz --vz-rosetta --runtime docker
export DOCKER_CONTEXT=colima-benchfetch
```

**LiveCodeBench** is opt-in. Preparing the sandbox pulls its pinned Python image but no problems. Fetching `delta6` downloads only the 175 additions (~134 MB); `release_v6` fetches all six shards (1,055 problems, ~4.49 GB). Do not compare a delta score with the cumulative release.

```sh
benchrun lcb list
benchrun lcb prepare
benchrun datasets fetch lcb:delta6
benchrun lcb run delta6 --base-url "$MODEL_URL" --model "$MODEL_ID" --limit 1
benchrun lcb resume RUN_ID
benchrun lcb status RUN_ID
```

**Repository repair** uses separate agent workspaces and clean verifier containers with no model credentials in the task container. Fetching task metadata doesn't pull hundreds of task images. Allow gigabytes per distinct image, choose a single task before a full run, and retain its job name for resume. The Mac can serve the model natively; repository images run as Linux/amd64.

```sh
uv pip install -e '.[swe,datasets]'
benchrun swe fetch verified
benchrun swe select verified
benchrun swe run verified --id astropy__astropy-12907 \
  --base-url "$MODEL_URL" --model "$MODEL_ID" --job astropy-smoke
# Or start a local backend directly:
benchrun swe run verified --id astropy__astropy-12907 --model-path /models/qwen-mlx
```

Other pack IDs: `pro-v2` (642), `pro-v2-hard` (51 of the same 642), `deepswe-1.1` (113). See [SWE-bench Verified](https://www.swebench.com/), [Scale Pro V2](https://github.com/scaleapi/SWE-bench_Pro-os/tree/v2.0.0/v2), [DeepSWE](https://github.com/datacurve-ai/deep-swe) and [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) for upstream protocols. Local-run scores depend on agent, model, resources, tool access and scorer; they are not official leaderboard submissions.

Repeat `swe run` with the same selection, model, flags and `--job` to resume. Under `$BENCHRUN_HOME/swe-jobs/JOB` (or the default state directory), completed `score.json` files are reused; a committed `model.patch` can be graded without generating it again. Interruption before that patch is saved restarts the affected agent task, not the whole selection.

Both agent and verifier run offline here. Some upstream Pro verifiers fetch missing dependencies; those need a provisioned environment and are not guaranteed to run offline. This is not Scale's Modal locked-protocol leaderboard or Datacurve's Pier/Modal leaderboard. Pro full and Hard share a single ~16.3 MB task download. The 96 GiB example VM is for subsets, **not** the complete Pro image cache. Stopping `colima stop benchfetch` preserves images for the next run.

## Test

```sh
uv pip install -e '.[dev,datasets,math,instructions]'
python -m pytest
```

The automated suite uses a loopback gateway and local stand-ins for model servers. It covers real SIGINT, cache-independent recovery, and direct and registered local datasets without downloading model weights. Optional grader tests require the pinned dependencies and NLTK data above. To check actual inference on your machine, run `benchrun run --model-path` with a local model and an installed backend as shown above.

## Credits and licenses

[llm-evalbox](https://github.com/Chedrian07/llm-evalbox) inspired the initial benchmark selection. BenchFetch code is [Apache-2.0](LICENSE). Bundled datasets and the vendored IFEval verifier retain their upstream licenses and attribution.
