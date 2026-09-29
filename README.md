# DiscoAgent

Supplementary material and code for the LAK '27 submission *DiscoAgent: AI Agents for Context-Aware, Theory-Based Learning Analytics Indicators from Trace Data*.

## Supplement

The supplement to the paper is in [`supplement.pdf`](supplement.pdf). It contains:

- **A. Prompts:** the exact prompts for Stage 1 (A.1) and Stage 2 (A.2), the RQ1 question-answering prompt with the information sources of each setting (A.3), the static LLM/VLM baselines (A.4), the LLM judge (A.5), and the non-agentic LLM baseline of RQ2 (A.6).
- **B. Context questions:** the 45 questions and reference answers per learning context used for RQ1. A few location and participant details are blinded for review.
- **C. Indicator evaluation (RQ2):** the expert rating instructions for construct relevance and evidence fidelity (C.1), and the ablations without Stage 1 and with traces only, covering variability, predictiveness and convergence with expert-crafted indicators (C.2).
- **D. User study (RQ3):** the full protocol and instruments of the expert study, including the pre-survey, both stages, the ranking and mental-effort items, and the post-survey.

## Repository

- [`system/`](system/): the DiscoAgent pipeline (Stage 1: Context Discovery, Stage 2: Theory Operationalization). [`system/README.md`](system/README.md) covers the requirements (Docker, Chrome with the Claude in Chrome extension, a claude.ai account), setup and all run options. To use DiscoAgent on your own learning environment, that README is all you need.
- [`analysis/`](analysis/): evaluation and analysis code, grouped by research question.
- [`user_study/`](user_study/): the web-based protocol of the expert user study (RQ3).

## Reproducing the paper

Set up the system first as described in [`system/README.md`](system/README.md#setup), and install the analysis dependencies with `pip install -r analysis/requirements.txt`.

**Data.** The learner trace data cannot be shared because of privacy and data-protection agreements with the participating institutions. To rerun the experiments, supply logs of your own. The paper gave the agent logs from 5 randomly sampled learners per context, at the context's `log_file` in `system/prompts.json` (e.g. `data/GlacierJournalism/sample5`). The evaluation scripts expect this layout:

```
data/<context>/
  sample5/          sampled logs given to the agent (path set by `log_file`)
  full/             logs of all learners, used to compute indicator values (RQ2)
  labels.csv        learning outcomes per learner (RQ2 predictiveness, where available)
  screenshot.png    one informative UI screenshot (RQ1 static VLM baseline)
ratings/            expert rating CSVs (RQ2)
```

**Contexts.** The paper uses six learning contexts, keyed in `system/prompts.json` as `GlacierJournalism`, `SpectrophotometryLab`, `LinearAlgebra`, `PharmaSim`, `Pensee` and `IntroCodingLab`.

### RQ1: Context understanding

RQ1 measures how many expert-curated questions about each learning context DiscoAgent answers correctly (45 per context: 15 each on task requirements, scaffolds and interface constraints). Each setting was run once per context.

**1. Add the questions.** Copy the questions and reference answers for a context from Section B of the supplement into the `questions` field of that context in [`system/prompts.json`](system/prompts.json). This replaces the stubs. The field groups the questions by the three categories:

```json
"questions": {
  "task_requirements": [
    {"question": "<question>", "answer": "<reference answer>"}
  ],
  "scaffolds": [ ... ],
  "constraints": [ ... ]
}
```

The agent only sees `question`. The reference `answer` is used only when judging the answers. Also fill in the context's `url` and put its sampled logs under `data/` (see [Data](#reproducing-the-paper)).

**2. Create the context documentation (Stage 1).** The five settings in step 3 use Stage 1 documentation built from different information sources:

```bash
export CONTEXT=PharmaSim   # or GlacierJournalism, IntroCodingLab, LinearAlgebra, Pensee, SpectrophotometryLab

./system/run_stage1_context_discovery.sh                # UI + logs  -> results/$CONTEXT/stage1_browser_logs_<ts>
BROWSER=false ./system/run_stage1_context_discovery.sh  # logs only  -> results/$CONTEXT/stage1_logs_<ts>
LOGS=false ./system/run_stage1_context_discovery.sh     # UI only    -> results/$CONTEXT/stage1_browser_<ts>
```

**3. Answer the questions.** `system/run_question_answering.sh` starts the agent in the same container as the two stages, gives it all questions of the context in one prompt and has it write `answers.csv` (columns `rubric,question_index,question,answer`). It takes the same environment variables as the stages (see [`system/README.md`](system/README.md#running)). `STAGE1_DIR` sets the Stage 1 documentation the agent gets, and `RUBRIC` (e.g. `RUBRIC=scaffolds`) answers only one category instead of all.

Each setting in the paper maps to one call. Replace `<ts>` with the timestamps of the Stage 1 runs from step 2:

| Setting | Command | Output under `results/$CONTEXT/qa/` |
|---|---|---|
| Doc only | `STAGE1_DIR=results/$CONTEXT/stage1_browser_logs_<ts> BROWSER=false LOGS=false ./system/run_question_answering.sh` | `doc_<ts>` |
| Doc + Follow-up | `STAGE1_DIR=results/$CONTEXT/stage1_browser_logs_<ts> ./system/run_question_answering.sh` | `doc_browser_logs_<ts>` |
| No doc | `./system/run_question_answering.sh` | `browser_logs_<ts>` |
| No UI | `STAGE1_DIR=results/$CONTEXT/stage1_logs_<ts> BROWSER=false ./system/run_question_answering.sh` | `doc_logs_<ts>` |
| No logs | `STAGE1_DIR=results/$CONTEXT/stage1_browser_<ts> LOGS=false ./system/run_question_answering.sh` | `doc_browser_<ts>` |

The folder name lists the information sources the agent had: `doc` (Stage 1 documentation), `browser` (the UI) and `logs`. Each folder holds `answers.csv`, `config.json` (with the exact prompt) and the agent's session transcript.

The static baselines answer the same questions in a single model call, without exploring the environment (prompts in Section A.4 of the supplement):

```bash
export ANTHROPIC_API_KEY=...
python analysis/RQ1/static_baselines.py --context $CONTEXT --mode llm      # the one-paragraph `description` from prompts.json
python analysis/RQ1/static_baselines.py --context $CONTEXT --mode vlm \
    --screenshot data/$CONTEXT/screenshot.png                              # one informative UI screenshot
python analysis/RQ1/static_baselines.py --context $CONTEXT --mode random   # uniform Yes/No, no model call
```

They write `answers.csv` to `results/$CONTEXT/qa/static_llm_<ts>/`, `static_vlm_<ts>/` and `random_<ts>/`. `--split-by-rubric` makes one call per question category instead of one combined call. The paper used it for the static LLM in all contexts except Linear Algebra Course and PharmaSim. The screenshots are not included.

**4. Judge the answers.** For each answer, an LLM judge (`gpt-5.4-mini`) decides whether it is correct, given the question and the reference answer from `prompts.json`. The judge prompt is in Section A.5 of the supplement.

```bash
export OPENAI_API_KEY=...
python analysis/RQ1/judge_answers.py results/$CONTEXT/qa/doc_browser_logs_<ts>/answers.csv
```

The script adds a column `correctness_gpt-5.4-mini` (`1` correct, `0` incorrect) to `answers.csv`. RQ1 reports the percentage of correct answers per setting, context and question category. `--judge human` grades the answers interactively instead, which is how we validated the judge on a stratified sample.

**5. Plot.** List each context's judged `answers.csv` per setting in [`analysis/RQ1/runs.json`](analysis/RQ1/runs.json). Then run:

```bash
python analysis/RQ1/plot_correctness.py   # figures/correctness_joint.pdf, plus the pooled percentages per setting
```

The script pools the verdicts per setting over the contexts and plots the share of correct answers by question category, with Wilson 95% CIs. It uses the LLM judge's verdicts. The static LLM, static VLM, random and human non-expert baselines are plotted when their `answers.csv` files (same format) are listed.

### RQ2: Construct operationalization quality

RQ2 compares four ways of getting indicators:
- DiscoAgent
- a non-agentic LLM
- generic AutoML features
- expert-crafted indicators from prior work, where available

It evaluates them on:
- expert-rated construct relevance and evidence fidelity
- convergence with the expert-crafted indicators
- variability and predictiveness

All scripts are in [`analysis/RQ2/`](analysis/RQ2/) and write the same result layout (`indicators.csv`, `implementation.py`), so every approach is evaluated the same way. Start with `export CONTEXT=PharmaSim`.

**1. Generate the indicators.**

```bash
# DiscoAgent: Stage 1, then Stage 2 with the context documentation
./system/run_stage1_context_discovery.sh
STAGE1_DIR=results/$CONTEXT/stage1_browser_logs_<ts> ./system/run_stage2_operationalization.sh

# Non-agentic LLM: one call with the task, constructs, description and ~100k tokens of sampled logs
export ANTHROPIC_API_KEY=...
python analysis/RQ2/baseline_llm_indicators.py --context $CONTEXT

# AutoML: generic features over the 30 most frequent event types
python analysis/RQ2/baseline_automl.py --context $CONTEXT --logs data/$CONTEXT/full

# Expert-crafted indicators (Spectrophotometry Lab, Linear Algebra Course, Pensée): wrap precomputed values
python analysis/RQ2/expert_indicators.py --context $CONTEXT --features-csv <expert_features.csv>
```

AutoML needs a log loader for each context. `analysis/RQ2/automl_features.py` has loaders for the log formats of the six contexts in the paper; for new data, add a loader there. The 30 event types are the most frequent ones over all learners in the logs passed with `--logs`. The paper passed the full logs, not the 5-learner sample. Use `--top-k` to change the number.

**2. Evaluate variability and predictiveness.** For every result directory, run each `implementation.py` on the full logs:

```bash
python analysis/RQ2/evaluate_indicators.py results/$CONTEXT/<run> \
    --logs data/$CONTEXT/full --labels data/$CONTEXT/labels.csv [--label-col <outcome>]
```

An indicator counts as *variable* if its computation finishes within 10 minutes, has at least two distinct values, no single value covers more than 95% of learners, and less than 50% of values are missing. *Predictiveness* is the out-of-fold Spearman correlation of a standardized 5-fold ridge regression on all variable indicators, repeated over five fold assignments. Leave out `--labels` for contexts without learning outcomes. For expert-crafted indicators, pass `--values-csv <run>/indicator_values.csv` instead of `--logs`.

**3. Collect expert ratings.** Create one blinded rating page per run and send it to the context expert:

```bash
python analysis/RQ2/annotation_page.py results/$CONTEXT/<run>   # prints the page ID -> run mapping
```

The expert rates each indicator's construct relevance (unrelated / associated / primarily driven) and flags evidence-fidelity issues (main input / context / transformation / other). Then they export `<id>_annotations.csv` from the page. The paper rated the indicators from DiscoAgent and the non-agentic LLM.

**4. List the runs in [`analysis/RQ2/runs.json`](analysis/RQ2/runs.json).** For each context, fill in:
- the result directory of each approach
- the rating CSVs
- the labels file

For the three contexts with expert-crafted indicators, two more fields matter:
- `convergence` maps expert features to constructs. It is already filled in as used in the paper and can stay as it is.
- `negate` lists DiscoAgent indicators whose direction is opposite to their construct (e.g. "lower = stronger control of variables"). These are indicator names from the paper's runs. A new DiscoAgent run produces different indicators, so check its `indicators.csv` and list the reversed ones instead.

**5. Aggregate and plot.**

```bash
python analysis/RQ2/summarize_ratings.py   # % related and % with evidence-fidelity issues
python analysis/RQ2/plot_rq2.py            # figures/indicators_relevance_fidelity.pdf, figures/indicators_variability_predictiveness_by_env.pdf
python analysis/RQ2/convergence.py         # figures/construct_validity_human_Disco.pdf
```

On the paper's runs, these scripts reproduce the RQ2 figures and numbers exactly.

### RQ3: User study

The user study with domain experts needs no analysis code. Its full protocol and instruments, from the consent form and pre-survey through both stages, the ranking and mental-effort items to the post-survey, are in Section D of the supplement.

Participants followed the protocol in [`user_study/user_study.html`](user_study/user_study.html), a single self-contained page that runs in any browser without a server. It walks the participant through all sections, shows the context configuration the agent received in each stage, and records the answers. Answers are kept in the browser's local storage while the participant works and are exported with the **Download JSON** button at the end. The page is set up with URL parameters, e.g. `user_study.html?participant_id=P01&env=Example&step1=312&step2=3412`:

| Parameter | Default | Meaning |
|---|---|---|
| `participant_id` | empty | ID stored with the answers |
| `env` | `Example` | Key in `LEARNING_CONTEXTS` in the page's script |
| `step1`, `step2` | `312`, `3412` | Order in which the interactions of Stage 1 and Stage 2 are shown, as a permutation of their numbers |
| `gating` | on | `off` lets the participant continue without answering every required item |
| `section` | first section | Opens the page at a given section |
