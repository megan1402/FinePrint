# Fine Print — developer entry points.
# Run `make` (or `make help`) to list every target.

PYTHON := python3
VENV   := .venv
BIN    := $(VENV)/bin
PY     := $(BIN)/python

.DEFAULT_GOAL := help
.PHONY: help setup test lint format typecheck check run run-sec index review unlabel score sample-events sample-holdout review-holdout split-holdout review-development review-test review-precision precision relabel sample-passages review-passages recall filter-passages review-events recall-events compare score-model threshold annotate-dry annotate annotate-holdout study study-all collect consolidate split-dataset review-dataset review-status compare-binary compare-silver phase7 phase7-report phase7-sequence phase7-stability candidate candidate-benchmark phase9-predict phase9-estimate phase9-teacher phase9-queue phase9-review phase9-score events events-status reactions site site-preview update deploy refresh student-errors silver-quality hybrid rubric-review-queue review-rubric teacher-review-queue review-teacher teacher-rescore quarantine collect-expansion collect-reserved silver-pool test-pool silver-label silver-audit silver-summary gold-estimate gold-run gold-score clean

help: ## List available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## Create the virtual environment and install all dependencies
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r backend/requirements.txt -r backend/requirements-dev.txt

test: ## Run the test suite
	$(PY) -m pytest

lint: ## Check style and formatting without modifying files
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: ## Auto-fix lint issues and reformat the code
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

typecheck: ## Run static type checking
	$(BIN)/mypy

check: lint typecheck test ## Run every gate CI runs, in the same order

run: ## Run the Phase 1 NVDA market-data example
	cd backend && ../$(PY) -m app.ingestion.market

run-sec: ## Run the Phase 2 SEC EDGAR example
	cd backend && ../$(PY) -m app.ingestion.sec

index: ## Show the local filing index built by the SEC example
	cd backend && ../$(PY) -m app.ingestion.store

review: ## Label golden-set snippets interactively
	cd backend && ../$(PY) -m app.evaluation.review

unlabel: ## Clear one label: make unlabel ID=k007
	@test -n "$(ID)" || { echo "usage: make unlabel ID=k007"; exit 1; }
	cd backend && ../$(PY) -m app.evaluation.review --clear $(ID)

score: ## Score the rule baseline against the labelled snippets
	cd backend && ../$(PY) -m app.evaluation.report

sample-events: ## Build the stratified precision sample from detected events
	cd backend && ../$(PY) -m app.evaluation.sample_events

sample-holdout: ## Second batch, excluding already-labelled events
	cd backend && ../$(PY) -m app.evaluation.sample_events \
		--output ../tests/fixtures/events_holdout.jsonl \
		--seed 20260122 \
		--exclude ../tests/fixtures/events_precision.jsonl

review-holdout: ## Label the held-out batch
	cd backend && ../$(PY) -m app.evaluation.review ../tests/fixtures/events_holdout.jsonl

split-holdout: ## Split the holdout into development and test partitions, grouped by ticker
	cd backend && ../$(PY) -m app.evaluation.split_holdout

review-development: ## Label the development partition
	cd backend && ../$(PY) -m app.evaluation.review ../tests/fixtures/holdout_development.jsonl

review-test: ## Label the test partition (only after the rubric is frozen)
	cd backend && ../$(PY) -m app.evaluation.review ../tests/fixtures/holdout_test.jsonl

review-precision: ## Label the precision sample
	cd backend && ../$(PY) -m app.evaluation.review ../tests/fixtures/events_precision.jsonl

precision: ## Per-class precision with Wilson confidence intervals
	cd backend && ../$(PY) -m app.evaluation.precision_report

relabel: ## Clear labels so snippets return to the queue: make relabel IDS="ev0009 ev0011"
	@test -n "$(IDS)" || { echo 'usage: make relabel IDS="ev0009 ev0011"'; exit 1; }
	cd backend && ../$(PY) -m app.evaluation.relabel $(IDS)

sample-passages: ## Build a rule-blind passage sample for recall
	cd backend && ../$(PY) -m app.evaluation.sample_passages

review-passages: ## Label the passage sample
	cd backend && ../$(PY) -m app.evaluation.review ../tests/fixtures/passages_recall.jsonl

recall: ## Recall and confusion matrix from labelled passages
	cd backend && ../$(PY) -m app.evaluation.recall_report

filter-passages: ## Narrow the passage sample to event-bearing passages
	cd backend && ../$(PY) -m app.evaluation.filter_passages

review-events: ## Label the event-bearing passage sample
	cd backend && ../$(PY) -m app.evaluation.review ../tests/fixtures/passages_events.jsonl

recall-events: ## Recall on event-bearing passages
	cd backend && ../$(PY) -m app.evaluation.recall_report ../tests/fixtures/passages_events.jsonl

compare: ## Compare the rule baseline with the zero-shot model (needs requirements-ml)
	cd backend && ../$(PY) -m app.models.compare

score-model: ## Score the zero-shot model on the labelled sets (needs requirements-ml)
	cd backend && ../$(PY) -m app.models.score

threshold: ## Sweep the model's acceptance threshold (needs requirements-ml)
	cd backend && ../$(PY) -m app.models.threshold

annotate-dry: ## Exercise the LLM annotation pipeline without API calls
	cd backend && ../$(PY) -m app.annotation.run_phase1 --dry-run

annotate: ## Annotate the human-labelled passages with an LLM (PROVIDER=deepseek)
	cd backend && ../$(PY) -m app.annotation.run_phase1 --provider $(or $(PROVIDER),deepseek)

annotate-holdout: ## Annotate the labelled development partition and compare
	cd backend && ../$(PY) -m app.annotation.run_phase1 \
		--provider $(or $(PROVIDER),deepseek) \
		--input ../tests/fixtures/holdout_development.jsonl \
		--output ../tests/fixtures/llm_holdout.jsonl

study: ## Event study over the local filings (TICKER=NVDA CIK=1045810)
	cd backend && ../$(PY) -m app.quant.event_study --ticker $(or $(TICKER),NVDA) --cik $(or $(CIK),1045810)

study-all: ## Cross-issuer event study with controls (BENCHMARK=SPY SAMPLES=1000)
	cd backend && ../$(PY) -m app.quant.corpus_study --benchmark $(or $(BENCHMARK),SPY) --samples $(or $(SAMPLES),1000)

collect: ## Download filings: make collect TICKERS="NVDA MSFT" [FORMS="8-K"] [LIMIT=5]
	@test -n "$(TICKERS)" || { echo 'usage: make collect TICKERS="NVDA MSFT" [FORMS="8-K"] [LIMIT=5]'; exit 1; }
	cd backend && ../$(PY) -m app.ingestion.collect $(TICKERS) \
		$(if $(FORMS),--forms $(FORMS),) \
		$(if $(LIMIT),--limit $(LIMIT),)

consolidate: ## Merge the labelled files into one audited dataset
	cd backend && ../$(PY) -m app.models.consolidate

split-dataset: ## Split the consolidated dataset into train and validation, grouped
	cd backend && ../$(PY) -m app.models.split_dataset

review-dataset: ## Review the flagged rows in the consolidated dataset
	cd backend && ../$(PY) -m app.models.review_dataset

review-status: ## Show how far through the review queue you are
	cd backend && ../$(PY) -m app.models.review_dataset --status

rubric-review-queue: ## Flag gold rows rubric 2026-12-10.1 may relabel (no labels changed)
	cd backend && ../$(PY) -m app.models.rubric_review

review-rubric: ## Review the rows flagged by rubric-review-queue; verdicts to rubric_reviewed.jsonl
	cd backend && ../$(PY) -m app.models.review_dataset \
		--queue ../data/consolidated/rubric_review_queue.jsonl \
		--reviewed ../data/consolidated/rubric_reviewed.jsonl \
		--progress ../data/consolidated/rubric_progress.json

teacher-review-queue: ## Queue gold rows that may conflict with the rubric (cached answers, no API)
	cd backend && ../$(PY) -m app.models.teacher_review

review-teacher: ## Review teacher_review_queue; verdicts to rubric_reviewed.jsonl (labels change only by your verdict)
	cd backend && ../$(PY) -m app.models.review_dataset \
		--queue ../data/consolidated/teacher_review_queue.jsonl \
		--reviewed ../data/consolidated/rubric_reviewed.jsonl \
		--progress ../data/consolidated/teacher_review_progress.json

teacher-rescore: ## After review: apply verdicts, re-score both teachers on corrected gold (no API)
	cd backend && ../$(PY) -m app.models.consolidate
	cd backend && ../$(PY) -m app.annotation.gold_eval compare \
		../tests/fixtures/llm_gold_deepseek-flash_2026-12-10.1.jsonl \
		../tests/fixtures/llm_gold_deepseek-v4-pro_2026-12-10.1.jsonl \
		--review-queue ../data/consolidated/teacher_review_queue.jsonl

quarantine: ## Hold the 28 flagged gold rows out of scoring (labels unchanged)
	cd backend && ../$(PY) -m app.models.quarantine

EXPANSION = $$(../$(PY) -c "from app.evaluation.expansion import EXPANSION_ISSUERS as E; print(' '.join(E))")
CORE = $$(../$(PY) -c "from app.evaluation.expansion import CORE_ISSUERS as C; print(' '.join(C))")

collect-expansion: ## Download expansion filings from EDGAR (needs SEC_USER_AGENT in .env; resumable)
	@set -a; . ./.env; set +a; test -n "$$SEC_USER_AGENT" || { echo 'set SEC_USER_AGENT="Name email" in .env first'; exit 1; }; \
	cd backend && \
	../$(PY) -m app.ingestion.collect $(CORE) $(EXPANSION) --forms 8-K --since 2019-01-01 --rps 8 && \
	../$(PY) -m app.ingestion.collect $(EXPANSION) --forms 10-K 10-Q --since 2021-01-01 --rps 8

RESERVED = $$(../$(PY) -c "from app.evaluation.reserved import RESERVED_ISSUERS as R; print(' '.join(sorted(R)))")

collect-reserved: ## Download the reserved test issuers' filings (for the blind test set only; resumable)
	@set -a; . ./.env; set +a; test -n "$$SEC_USER_AGENT" || { echo 'set SEC_USER_AGENT="Name email" in .env first'; exit 1; }; \
	cd backend && \
	../$(PY) -m app.ingestion.collect $(RESERVED) --forms 8-K --since 2019-01-01 --rps 4 && \
	../$(PY) -m app.ingestion.collect $(RESERVED) --forms 10-K 10-Q --since 2021-01-01 --rps 4

test-pool: ## Sample the blind test pool from the reserved issuers only (no API, no labels)
	cd backend && ../$(PY) -m app.evaluation.test_pool $(ARGS)

silver-pool: ## Sample the silver candidate pool from the local corpus (no API)
	cd backend && ../$(PY) -m app.evaluation.silver_pool $(ARGS)

silver-label: ## Phase 6: teacher-label the pool: make silver-label MODEL=deepseek-flash ARGS="--budget-usd .. --input-price .." (calls the API)
	cd backend && set -a && . ../.env && set +a && ../$(PY) -m app.annotation.silver_label run --model $(MODEL) --confirm-cost $(ARGS)

silver-audit: ## Phase 6: choose passages for the second-opinion teacher (no API call)
	cd backend && ../$(PY) -m app.annotation.silver_label select-audit $(ARGS)

silver-summary: ## Phase 6: silver label counts and teacher agreement (no API call)
	cd backend && ../$(PY) -m app.annotation.silver_label summary $(ARGS)

gold-estimate: ## Phase 5: measure gold prompts and estimate cost (no API call)
	cd backend && ../$(PY) -m app.annotation.gold_eval estimate $(ARGS)

gold-run: ## Phase 5: DeepSeek on every gold row: make gold-run MODEL=deepseek-flash (calls the API)
	cd backend && ../$(PY) -m app.annotation.gold_eval run --model $(MODEL) --confirm-cost $(ARGS)

gold-score: ## Phase 5: score stored gold answers: make gold-score MODEL=deepseek-flash
	cd backend && ../$(PY) -m app.annotation.gold_eval score \
		--annotations ../tests/fixtures/llm_gold_$(MODEL)_2026-12-10.1.jsonl

compare-silver: ## Phase 6: gold vs silver vs combined binary students: make compare-silver [DEVICE=mps] [ARGS="--save-final"]
	cd backend && ../$(PY) -m app.models.compare_silver --device $(or $(DEVICE),cpu) $(ARGS)

phase7: ## Phase 7 DistilBERT experiments: make phase7 EXP="e71_metadata" [LABELS=corrected] [DEVICE=mps] [ARGS="--base e74_sequential --threshold-cv"]
	cd backend && ../$(PY) -m app.models.phase7 run $(EXP) --labels $(or $(LABELS),original) --device $(or $(DEVICE),cpu) $(ARGS)

phase7-sequence: ## Phase 7 on corrected gold, in order, resumable: baseline/7.1/7.1b -> 7.2-7.4 on the best (historical rule applied) -> 7.5 -> 7.6 [DEVICE=mps]
	cd backend && set -e; P7="../$(PY) -m app.models.phase7"; L="--labels corrected --device $(or $(DEVICE),cpu)"; \
	$$P7 run baseline e71_metadata e71b_date_relation $$L; \
	ON=$$($$P7 best baseline e71_metadata e71b_date_relation --labels corrected 2>/dev/null | tail -1); echo "7.2-7.4 on $$ON"; \
	$$P7 run e72_confident_silver e73_gold_x3 e74_sequential --on $$ON $$L; \
	BEST=$$($$P7 best $$ON e72_confident_silver e73_gold_x3 e74_sequential --labels corrected 2>/dev/null | tail -1); echo "7.5 on $$BEST"; \
	$$P7 run --base $$BEST --threshold-cv $$L; \
	FINAL=$$($$P7 best $$BEST $$BEST+thr --labels corrected 2>/dev/null | tail -1); echo "7.6 on $$FINAL"; \
	$$P7 run --base $$FINAL --seed 1 $$L; \
	$$P7 run --base $$FINAL --seed 2 $$L; \
	$$P7 report --labels corrected

phase7-report: ## Phase 7: rebuild the report from finished experiments (no training): make phase7-report [LABELS=corrected]
	cd backend && ../$(PY) -m app.models.phase7 report --labels $(or $(LABELS),original)

phase7-stability: ## Phase 7: per-seed, ensemble and training-fold calibration analysis from cached predictions (no training)
	cd backend && ../$(PY) -m app.models.phase7_calibration --family "baseline=baseline,baseline@seed1,baseline@seed2" --family "e74=e74_sequential,e74_sequential@seed1,e74_sequential@seed2" --device $(or $(DEVICE),cpu)

candidate: ## Phase 9 candidate: 7.4 (silver then gold) x 3 seeds on all gold + silver, mean score, 0.5, historical rule [DEVICE=mps]
	cd backend && ../$(PY) -m app.models.candidate train --spec e74_sequential --seeds 20261129 1 2 --device $(or $(DEVICE),cpu)

candidate-benchmark: ## Phase 9 candidate: load time, latency, throughput, memory (silver passages): make candidate-benchmark [MEMBERS=1] [DEVICE=cpu]
	cd backend && ../$(PY) -m app.models.candidate benchmark --device $(or $(DEVICE),cpu) $(if $(MEMBERS),--members $(MEMBERS),)

phase9-predict: ## Phase 9: frozen candidate on both blind test pools (local, no API)
	cd backend && ../$(PY) -m app.evaluation.phase9 predict --device $(or $(DEVICE),cpu)

phase9-estimate: ## Phase 9: DeepSeek-flash cost for the test pools (no API call)
	cd backend && ../$(PY) -m app.evaluation.phase9 estimate

phase9-teacher: ## Phase 9: DeepSeek-flash on the test pools: make phase9-teacher ARGS="--budget-usd .. --input-price .. --cached-input-price .. --output-price .." (calls the API)
	cd backend && set -a && . ../.env && set +a && ../$(PY) -m app.evaluation.phase9 teacher --confirm-cost $(ARGS)

phase9-queue: ## Phase 9: blind review queue of candidate/Flash disagreements (no API)
	cd backend && ../$(PY) -m app.evaluation.phase9 queue

phase9-review: ## Phase 9: review the disagreements, blind (resumable; q saves and quits)
	cd backend && ../$(PY) -m app.models.review_dataset \
		--queue ../data/test/phase9/review_queue.jsonl \
		--reviewed ../data/test/phase9/reviewed.jsonl \
		--progress ../data/test/phase9/review_progress.json

phase9-score: ## Phase 9: scores per pool and the replacement gate [ARGS=--partial]
	cd backend && ../$(PY) -m app.evaluation.phase9 score $(ARGS)

# --- Public MVP: filings -> events.db -> static site ----------------------------
MVP_TICKERS := AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD INTC QCOM JPM WFC JNJ LLY UNH XOM CVX WMT DIS
MVP_SINCE   := 2025-01-01
ENV_LOAD    := set -a && [ ! -f ../.env ] || . ../.env && set +a &&

events: ## Detect, type and store events for downloaded filings (resumable): make events [TICKERS="AAPL"] [LIMIT=5] [DEVICE=mps]
	cd backend && $(ENV_LOAD) ../$(PY) -m app.pipeline.run process \
		--tickers $(or $(TICKERS),$(MVP_TICKERS)) --since $(or $(SINCE),$(MVP_SINCE)) \
		--device $(or $(DEVICE),mps) $(if $(LIMIT),--limit $(LIMIT),) $(ARGS)

events-retype: ## Re-type stored events with the current rules (no model, no network)
	cd backend && ../$(PY) -m app.pipeline.run retype

events-hidden: ## List the events left off the site, for review
	@cd backend && ../$(PY) -m app.pipeline.run hidden

events-status: ## Counts in data/events/events.db
	cd backend && ../$(PY) -m app.pipeline.run status

reactions: ## Price moves after each stored event (adjusted closes, minus SPY; fetches prices)
	cd backend && ../$(PY) -m app.pipeline.run reactions

site: ## Build the static site into data/site [REACTIONS=1 to show market moves]
	cd backend && ../$(PY) -m app.site.build $(if $(REACTIONS),--show-reactions,)

site-preview: ## Serve data/site at http://localhost:8000
	cd data/site && ../../$(PY) -m http.server 8000

DAYS        ?= 7
RECENT       = $(shell $(PY) -c "import datetime as d; print(d.date.today() - d.timedelta(days=$(DAYS)))")
BROAD        = $$(../$(PY) -m app.ingestion.universe broad)

refresh: ## Fetch and process the last DAYS days (default 7): S&P 500 8-Ks + all forms for the featured 20, then build the site
	cd backend && $(ENV_LOAD) ../$(PY) -m app.ingestion.collect $(BROAD) --forms 8-K --since $(RECENT)
	cd backend && $(ENV_LOAD) ../$(PY) -m app.ingestion.collect $(MVP_TICKERS) --since $(RECENT)
	cd backend && $(ENV_LOAD) ../$(PY) -m app.pipeline.run process --tickers $(MVP_TICKERS) --since $(RECENT) --device $(or $(DEVICE),cpu)
	cd backend && $(ENV_LOAD) ../$(PY) -m app.pipeline.run process --tickers $(BROAD) --forms 8-K --since $(RECENT) --device $(or $(DEVICE),cpu)
	$(MAKE) site

deploy: ## Upload data/site to Cloudflare Pages (needs `npx wrangler@3 login` once) [PROJECT=signalforge]
	@test -f data/site/index.html || { echo "run make site first"; exit 1; }
	npx --yes wrangler@3 pages deploy data/site --project-name $(or $(PROJECT),signalforge) --branch main

update: ## Incremental refresh: new filings for the MVP companies -> events -> reactions -> site
	cd backend && $(ENV_LOAD) ../$(PY) -m app.ingestion.collect $(or $(TICKERS),$(MVP_TICKERS)) --since $(or $(SINCE),$(MVP_SINCE))
	$(MAKE) events TICKERS="$(or $(TICKERS),$(MVP_TICKERS))"
	$(MAKE) reactions
	$(MAKE) site

student-errors: ## Phase 6: student vs DeepSeek errors by event type and cause (no training, no API)
	cd backend && ../$(PY) -m app.models.student_errors $(ARGS)

silver-quality: ## Phase 6: silver label audit, Flash vs v4-pro (no API)
	cd backend && ../$(PY) -m app.annotation.silver_audit $(ARGS)

compare-binary: ## Phase 2 binary comparison: make compare-binary [DEVICE=mps] [ARGS="--models tfidf"]
	cd backend && ../$(PY) -m app.models.compare_binary --device $(or $(DEVICE),cpu) $(ARGS)

hybrid: ## Phase 4 hybrid simulation (offline, no API calls): make hybrid [ARGS="--input-price IN --output-price OUT"]  (USD per million tokens)
	cd backend && ../$(PY) -m app.models.hybrid $(ARGS)

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
