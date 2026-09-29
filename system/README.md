# DiscoAgent system

This folder has the code that runs the two stages of the DiscoAgent pipeline on a learning environment of your choice.

| Stage | Script | Artifacts |
|---|---|---|
| 1. Context Discovery | `run_stage1_context_discovery.sh` | `learning_process.md` |
| 2. Theory Operationalization | `run_stage2_operationalization.sh` | `indicators.csv`, `implementation.py` |

Each run starts Claude Code (v2.1.228, `claude-opus-4-8`) in a fresh Docker container. The container only holds the prompt, the sampled learner logs and, for Stage 2, the context documentation from Stage 1. The agent works in bypass-permissions mode inside the container and reaches the learning environment through your local Chrome browser.

## Files

- `prompts.json`: the prompt templates and the configuration for each learning context. Each context has its theoretical constructs (`theoretical_constructs`), the learner task (`task`), the environment URL with demo credentials (`url`) and the path to the sampled logs (`log_file`). URLs and credentials are redacted for anonymity.
- `common.sh`: builds the image, runs the agent and copies the artifacts and the session transcript into the result directory.
- `Dockerfile`, `requirements.txt`: the agent's environment (Node 22, Python 3 with pandas, polars, scikit-learn and other libraries).
- `claude/`: Claude Code settings and the first-run state, so the agent starts without onboarding dialogs.
- `login.sh`: one-time sign-in (see below).

## Requirements

- Docker and `jq` on the host
- Google Chrome (or another Chromium-based browser) with the [Claude in Chrome extension](https://chromewebstore.google.com/detail/claude/fcoeoabgfenejglbffodgkkbkcdhcgfn), version 1.0.36 or later
- A claude.ai account on a Pro, Max, Team or Enterprise plan

### Why a claude.ai login and not an API key

The browser runs on the host, not in the container. Claude Code connects to the Claude in Chrome extension through Anthropic's browser bridge, and that connection only accepts a claude.ai login. With an API key, Claude Code turns the Chrome integration off even when `--chrome` is passed (see the [Claude Code docs](https://code.claude.com/docs/en/chrome)).

## Setup

1. **Sign Claude Code in once.** Run
   ```bash
   ./system/login.sh
   ```
   and follow the `/login` flow. The script saves the login to `system/claude/.credentials.json`, which git ignores. Every later image build copies it into the container.
2. **Connect the browser.** Open Chrome, install the extension and sign it in to the **same** claude.ai account. Keep Chrome open while the agent runs. The agent opens its own tabs in a tab group that it controls.
3. **Log in to the learning environment if needed.** The agent shares Chrome's cookies and login state. For environments without demo learner accounts, log in manually before the run.
4. **Configure the context.** Add a context to `prompts.json` with its `theoretical_constructs`, `task`, `url` (URL and demo learner credentials of your learning environment) and `log_file`, or fill in the redacted `url` of an existing one.

## Data

Put a sample of your learner logs under `DATA_DIR` at the path given by the context's `log_file`, e.g. `data/GlacierJournalism/sample5`. This can be one file (CSV or Parquet) or a directory of files. A few learners are enough: the agent reads the sample to learn the log format and how learners behave. The indicators are computed on the full logs afterwards (see [Running](#running)).

## Running

Run the scripts from any directory. They use these environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `CONTEXT` | `GlacierJournalism` | Key in `prompts.json` |
| `BROWSER` | `true` | Give the agent access to the UI via Chrome |
| `LOGS` | `true` | Mount the sampled logs |
| `INTERACTIVE` | `false` | Open the Claude Code TUI, so you can watch or message the agent |
| `DATA_DIR` | `./data` (repo root) | Root folder for `log_file` paths |
| `RESULTS_DIR` | `./results` (repo root) | Where each run's result directory goes |
| `MODEL` | `claude-opus-4-8` | Model passed to Claude Code |
| `STAGE1_DIR` | unset | Stage 2 only: a Stage 1 result directory, whose `learning_process.md` is given to the agent |

The full pipeline:

```bash
# Stage 1: discover the learning context from the UI and logs
CONTEXT=PharmaSim ./system/run_stage1_context_discovery.sh
# -> results/PharmaSim/stage1_browser_logs_<ddmmyy_hhmm>/learning_process.md

# Stage 2: operationalize the constructs using the context documentation
CONTEXT=PharmaSim STAGE1_DIR=results/PharmaSim/stage1_browser_logs_<ddmmyy_hhmm> \
  ./system/run_stage2_operationalization.sh
# -> results/PharmaSim/stage2_doc_browser_logs_<ddmmyy_hhmm>/{indicators.csv,implementation.py}
```

Each result directory has:
- the stage's artifacts
- `config.json`, with the exact prompt, model and information sources
- the agent's Claude Code session transcript (`.jsonl`)

To compute indicator values for all learners, run the generated script on the full logs:

```bash
python implementation.py <path-to-full-logs>   # writes indicator_values.csv
```
