# ----------------------------------
#          INSTALL & TEST
# ----------------------------------

install_requirements:
	@pip install -r requirements.txt

check_code:
	@flake8 scripts/* pokerStats/*.py

black:
	@black scripts/* pokerStats/*.py


test:
	@coverage run -m pytest tests/*.py
	@coverage report -m --omit="${VIRTUAL_ENV}/lib/python*"

ftest:
	@Write me

clean:
	@rm -f */version.txt
	@rm -f .coverage
	@rm -fr */__pycache__ */*.pyc __pycache__
	@rm -fr build dist
	@rm -fr deepSculpt-*.dist-info
	@rm -fr deepSculpt.egg-info

install:
	@pip install . -U

all: clean install test black check_code

# ----------------------------------
#          RUST ENGINE
# ----------------------------------

# Rebuild the Rust engine into the project environment (needed after editing engine/src)
engine:
	@uv sync --reinstall-package pokerengine

# Rule scenarios, evaluator checks and chip-conservation property tests
engine-test:
	@cd engine && cargo test --release
	@uv run pytest tests/test_engine.py -q

# Hands per second on one core, random play
engine-bench:
	@cd engine && cargo run --release --bin bench

# Compare every decision and payoff against PokerKit (HANDS=2000000 WORKERS=10)
engine-diff:
	@uv run python -m tests.engine_diff --hands $(or $(HANDS),200000) --workers $(or $(WORKERS),8)

# Watch hands in the terminal (PLAYERS=2..6, DELAY=seconds per action)
watch:
	@uv run python -m pokerStats.viewer --players $(or $(PLAYERS),6) --delay $(or $(DELAY),0.9)

# Long self-play run for all table sizes. Run it again to continue after a stop or a crash.
# The first time it starts from START if that network is there, otherwise from zero.
RUN ?= checkpoints/next.pt
START ?= models/quiet_9.pt
# EXTRA adds settings to try, for example EXTRA="--options 0.005"
# Minutes for the whole run, restarts included
TOTAL ?= 600
train-more:
	uv run --no-sync python -u -m pokerStats.learn.train --players 2 3 4 5 6 7 8 9 --tables 4096 --all-formats --pot-scale 0.5 \
		--anchor 0.2 --anchor-decay 0.99 --clip 0.05 --entropy 0.004 --entropy-final 0.002 --lr 2e-4 \
		--other-cards 4 --preflop-carry 0.3 $(EXTRA) \
		$(if $(wildcard $(LESSONS)/*.npz),--thoughts $(LESSONS) --thought-coef 1.0 --reward-share 0.1) \
		--minutes $(TOTAL) --keep-every 120 --no-report --out $(RUN) \
		$(if $(wildcard $(RUN)),--resume $(RUN),$(if $(wildcard $(START)),--resume $(START) --weights-only))

# Solved hands for train-more; run it beside the training and start it again with the newest network
LESSONS ?= checkpoints/solved
LEAF ?= models/leaf.pt
lessons:
	uv run --no-sync python -m pokerStats.learn.think --model $(or $(MODEL),models/quiet_9.pt) --out $(LESSONS) \
		$(if $(wildcard $(LEAF)),--leaf $(LEAF)) --minutes $(MINUTES) --workers $(or $(WORKERS),6) --seed $$(date +%s | tail -c 6)

# Bluffing, trapping, bluff-catching and folding on the river, against balanced play
skills:
	uv run --no-sync python -m pokerStats.learn.skills --models $(or $(MODEL),models/quiet_9.pt)

# A match between two networks: make duel MODEL=new.pt AGAINST=old.pt
duel:
	uv run --no-sync python -m scripts.duel $(or $(MODEL),models/quiet_9.pt) $(or $(AGAINST),models/all_sizes_9.pt)

# Scores RUN every 30 minutes while it trains and keeps its strongest version; start it beside train-more
referee:
	uv run --no-sync python -u -m scripts.referee --run $(RUN:.pt=_avg.pt) --reference models/all_sizes_9.pt --every 30 --floor -15 \
		--spots models/river_spots.json --pid $$(pgrep -f "[l]earn.train.*--out $(RUN)" | tail -1)

# Training speed of this computer, in hands per second (3 minutes; TABLES=8192 to try more tables at once)
speed:
	uv run --no-sync python -u -m pokerStats.learn.train --players 2 3 4 5 6 7 8 9 --tables $(or $(TABLES),4096) --all-formats --pot-scale 0.5 \
		--anchor 0.2 --anchor-decay 0.99 --clip 0.05 --other-cards 4 --preflop-carry 0.3 --minutes 3 --no-report \
		--resume $(START) --weights-only --out checkpoints/speed.pt

# What better choices before the flop would have earned
preflop:
	uv run --no-sync python -m pokerStats.learn.preflop --models $(or $(MODEL),models/quiet_9.pt) --players $(or $(PLAYERS),6)

MINUTES ?= 30
train-mini:
	uv run python -m pokerStats.learn.train --players $(or $(PLAYERS),2) --minutes $(MINUTES) --out checkpoints/mini_$(or $(PLAYERS),2)p.pt

# The trained agent's most notable hands, replayed in the table viewer
highlights:
	uv run python -m pokerStats.learn.highlights --model $(or $(MODEL),models/quiet_9.pt) --players $(or $(PLAYERS),6)

# One network for every table size from 2 to 9 players
train-all:
	uv run python -m pokerStats.learn.train --players 2 3 4 5 6 7 8 9 --minutes $(MINUTES) --tables 4096 --out checkpoints/all_sizes.pt

learn-test:
	uv run pytest tests/test_learn.py -q

# The agent thinking on the turn and river against the same network without search
search-match:
	uv run python -m pokerStats.learn.search --model $(or $(MODEL),models/quiet_9.pt) --decks $(or $(DECKS),1000)

.PHONY: train-more lessons skills preflop duel referee speed search-match engine engine-test engine-bench engine-diff watch train-mini train-all learn-test highlights

# ----------------------------------
#          RL TRAINING
# ----------------------------------

train:
	python -m pokerStats.rl.self_play_trainer

train-render:
	python -m pokerStats.rl.self_play_trainer --render

eval-rl:
	python scripts/eval_rl.py

eval-rl-legacy:
	python scripts/eval_rl.py --legacy

# Colab training (configurable hand counts + table size)
PHASE1_HANDS ?= 20000
PHASE2_HANDS ?= 50000
PHASE3_HANDS ?= 20000
NUM_PLAYERS ?= 6
RENDER_EVERY ?= 5000

train-colab:
ifeq ($(USE_CFR),1)
	python -c "from pokerStats.rl.self_play_trainer import MultiAgentTrainer, CFG; \
		from pokerStats.cfr.distillation import BlueprintTeacher; \
		CFG['num_players']=$(NUM_PLAYERS); \
		CFG['phase1_hands']=$(PHASE1_HANDS); \
		CFG['phase2_hands']=$(PHASE2_HANDS); \
		CFG['phase3_hands']=$(PHASE3_HANDS); \
		CFG['render_every']=$(RENDER_EVERY); \
		teacher = BlueprintTeacher('$(CFR_BLUEPRINT)', '$(CFR_ABSTRACTION)'); \
		MultiAgentTrainer(CFG, blueprint_teacher=teacher).train()"
else
	python -c "from pokerStats.rl.self_play_trainer import MultiAgentTrainer, CFG; \
		CFG['num_players']=$(NUM_PLAYERS); \
		CFG['phase1_hands']=$(PHASE1_HANDS); \
		CFG['phase2_hands']=$(PHASE2_HANDS); \
		CFG['phase3_hands']=$(PHASE3_HANDS); \
		CFG['render_every']=$(RENDER_EVERY); \
		MultiAgentTrainer(CFG).train()"
endif

train-colab-quick:
	$(MAKE) train-colab PHASE1_HANDS=5000 PHASE2_HANDS=10000 PHASE3_HANDS=5000

train-colab-full:
	$(MAKE) train-colab PHASE1_HANDS=50000 PHASE2_HANDS=200000 PHASE3_HANDS=50000

# Table size presets — same network, different player counts
train-colab-2max:
	$(MAKE) train-colab NUM_PLAYERS=2

train-colab-3max:
	$(MAKE) train-colab NUM_PLAYERS=3

train-colab-6max:
	$(MAKE) train-colab NUM_PLAYERS=6

train-colab-8max:
	$(MAKE) train-colab NUM_PLAYERS=8

# ── Full hybrid agent training (PPO + CFR) ──────────────
# Best agent for a given table size — runs both pipelines
train-hybrid:
	$(MAKE) cfr-colab-full
	$(MAKE) train-colab-full NUM_PLAYERS=$(NUM_PLAYERS)

train-hybrid-quick:
	$(MAKE) cfr-colab-quick
	$(MAKE) train-colab-quick NUM_PLAYERS=$(NUM_PLAYERS)

train-hybrid-6max:
	$(MAKE) train-hybrid NUM_PLAYERS=6

train-hybrid-8max:
	$(MAKE) train-hybrid NUM_PLAYERS=8

# ── Unified training (CFR distillation into single network) ──
# Trains CFR blueprint first, then PPO with distillation loss
USE_CFR ?= 0
CFR_BLUEPRINT ?= checkpoints/cfr/blueprint.npz
CFR_ABSTRACTION ?= checkpoints/cfr/abstraction.npz

train-unified:
	$(MAKE) cfr-colab-full
	$(MAKE) train-colab-full NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1

train-unified-quick:
	$(MAKE) cfr-colab-quick
	$(MAKE) train-colab-quick NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1

train-unified-6max:
	$(MAKE) train-unified NUM_PLAYERS=6

train-unified-8max:
	$(MAKE) train-unified NUM_PLAYERS=8

# ── Step 1: CFR on CPU (no GPU needed) ───────────────────
# Benchmark: ~0.5 iter/s on Colab CPU
#   XXS=100 (~3min)  XS=1k (~35min)  S=3k (~2.5h)  M=10k (~8h)
#   L=50k (~3days)   XL=250k (~2wks)  XXL=500k (weeks)

cfr-xxs:
	$(MAKE) cfr-train CFR_BUCKETS=10 CFR_SAMPLES=100 CFR_ITERS=100 CFR_RENDER=50 CFR_LOG=50

cfr-xs:
	$(MAKE) cfr-train CFR_BUCKETS=20 CFR_SAMPLES=500 CFR_ITERS=1000 CFR_RENDER=500 CFR_LOG=500

cfr-s:
	$(MAKE) cfr-train CFR_BUCKETS=30 CFR_SAMPLES=500 CFR_ITERS=3000 CFR_RENDER=1000 CFR_LOG=1000

cfr-m:
	$(MAKE) cfr-train CFR_BUCKETS=50 CFR_SAMPLES=1000 CFR_ITERS=10000 CFR_RENDER=2000 CFR_LOG=2000

cfr-l:
	$(MAKE) cfr-train CFR_BUCKETS=200 CFR_SAMPLES=5000 CFR_ITERS=50000 CFR_RENDER=10000 CFR_LOG=5000

cfr-xl:
	$(MAKE) cfr-train CFR_BUCKETS=350 CFR_SAMPLES=7500 CFR_ITERS=250000 CFR_RENDER=25000 CFR_LOG=25000

cfr-xxl:
	$(MAKE) cfr-train CFR_BUCKETS=500 CFR_SAMPLES=10000 CFR_ITERS=500000 CFR_RENDER=50000 CFR_LOG=50000

# ── Step 2: PPO+distillation on GPU (needs blueprint) ───
# Upload blueprint via zip-output from step 1, then run this

ppo-xxs:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=500 PHASE2_HANDS=1000 PHASE3_HANDS=500

ppo-xs:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=5000 PHASE2_HANDS=10000 PHASE3_HANDS=5000

ppo-s:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=10000 PHASE2_HANDS=30000 PHASE3_HANDS=10000

ppo-m:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=20000 PHASE2_HANDS=50000 PHASE3_HANDS=20000

ppo-l:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=50000 PHASE2_HANDS=200000 PHASE3_HANDS=50000

ppo-xl:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=75000 PHASE2_HANDS=350000 PHASE3_HANDS=75000

ppo-xxl:
	$(MAKE) train-colab NUM_PLAYERS=$(NUM_PLAYERS) USE_CFR=1 \
		PHASE1_HANDS=100000 PHASE2_HANDS=500000 PHASE3_HANDS=100000

# ── All-in-one (both steps on same instance) ────────────
train-xxs:
	$(MAKE) cfr-xxs
	$(MAKE) ppo-xxs

train-xs:
	$(MAKE) cfr-xs
	$(MAKE) ppo-xs

train-s:
	$(MAKE) cfr-s
	$(MAKE) ppo-s

train-m:
	$(MAKE) cfr-m
	$(MAKE) ppo-m

train-l:
	$(MAKE) cfr-l
	$(MAKE) ppo-l

train-xl:
	$(MAKE) cfr-xl
	$(MAKE) ppo-xl

train-xxl:
	$(MAKE) cfr-xxl
	$(MAKE) ppo-xxl

# Watch random agent play 10 hands (no checkpoint needed)
demo:
	python scripts/demo_play.py --hands 10 --delay 0.5 --players 3

# Watch with MCTS search enabled
demo-search:
	python scripts/demo_play.py --hands 10 --delay 0.5 --players 3 --search --simulations 50

# Watch random agent vs different opponents
demo-vs-maniac:
	python scripts/demo_play.py --hands 10 --opponent maniac --players 3

demo-vs-nit:
	python scripts/demo_play.py --hands 10 --opponent nit --players 3

demo-vs-tag:
	python scripts/demo_play.py --hands 10 --opponent tight-aggressive --players 4

# Watch a trained agent play (after training or downloading a checkpoint)
demo-trained:
	python scripts/demo_play.py --hands 10 --checkpoint checkpoints/best.pt --opponent fish --players 3

# Watch trained agent with MCTS
demo-trained-search:
	python scripts/demo_play.py --hands 10 --checkpoint checkpoints/best.pt --opponent fish --players 3 --search

# Full table 6-max demo
demo-6max:
	python scripts/demo_play.py --hands 5 --players 6 --delay 0.3

# ----------------------------------
#          CFR TRAINING
# ----------------------------------

CFR_DIR ?= checkpoints/cfr
CFR_BUCKETS ?= 50
CFR_SAMPLES ?= 1000
CFR_ITERS ?= 5000
CFR_RENDER ?= 500
CFR_LOG ?= 500
CFR_MIN_VISITS ?= 1

# Full CFR pipeline: abstraction → solve → blueprint
cfr-train: cfr-abstraction cfr-solve cfr-blueprint

cfr-abstraction:
	@mkdir -p $(CFR_DIR)
	python scripts/train_cfr.py --phase abstraction \
		--output-dir $(CFR_DIR) \
		--n-buckets $(CFR_BUCKETS) \
		--n-samples $(CFR_SAMPLES)

cfr-solve:
	python scripts/train_cfr.py --phase solve \
		--output-dir $(CFR_DIR) \
		--iterations $(CFR_ITERS) \
		--render-every $(CFR_RENDER) \
		--log-every $(CFR_LOG)

cfr-blueprint:
	python scripts/train_cfr.py --phase blueprint \
		--output-dir $(CFR_DIR) \
		--min-visits $(CFR_MIN_VISITS)

# Resume CFR training from checkpoint
cfr-resume:
	python scripts/train_cfr.py --phase solve \
		--output-dir $(CFR_DIR) \
		--iterations $(CFR_ITERS) \
		--render-every $(CFR_RENDER) \
		--log-every $(CFR_LOG) \
		--resume $(CFR_DIR)/solver_final.npz

# Presets (all include rendered demo hands)
cfr-colab-quick:
	$(MAKE) cfr-train CFR_BUCKETS=20 CFR_SAMPLES=500 CFR_ITERS=5000 CFR_RENDER=1000 CFR_LOG=500

cfr-colab:
	$(MAKE) cfr-train CFR_BUCKETS=50 CFR_SAMPLES=1000 CFR_ITERS=50000 CFR_RENDER=10000 CFR_LOG=5000

cfr-colab-full:
	$(MAKE) cfr-train CFR_BUCKETS=200 CFR_SAMPLES=10000 CFR_ITERS=500000 CFR_RENDER=50000 CFR_LOG=25000

# Test Kuhn poker convergence (instant sanity check)
cfr-test-kuhn:
	python -c "from pokerStats.cfr.cfr_solver import KuhnCFRSolver; \
		s = KuhnCFRSolver(); s.train(10000); \
		print('Kuhn Nash strategies:'); \
		[print(f'  {k:10s}  pass={v.average_strategy()[0]:.3f}  bet={v.average_strategy()[1]:.3f}') \
		 for k,v in sorted(s.info_sets.items())]"

# Run CFR tests only
cfr-test:
	python -m pytest tests/test_abstraction.py tests/test_cfr_solver.py tests/test_hybrid_agent.py -v --tb=short

# ── Zip repo (upload to Colab) ───────────────────────────
zip-repo:
	@rm -f pokerStats-repo.zip
	zip -r pokerStats-repo.zip \
		pokerStats/ scripts/ tests/ reference/ \
		Makefile setup.py requirements.txt CLAUDE.md \
		-x "*/__pycache__/*" "*.pyc" "*/.DS_Store"
	@echo ""
	@echo "  ✓ pokerStats-repo.zip"
	@ls -lh pokerStats-repo.zip

# ── Zip outputs (download from Colab) ───────────────────
# zip-output: everything (CFR + PPO checkpoints + data)
zip-output:
	@rm -f pokerStats-output.zip
	zip -r pokerStats-output.zip \
		checkpoints/ data/ \
		-x "*/__pycache__/*"
	@echo ""
	@echo "  ✓ pokerStats-output.zip"
	@ls -lh pokerStats-output.zip

# zip-cfr: just the CFR blueprint (download after CPU step, upload to GPU step)
zip-cfr:
	@rm -f pokerStats-cfr.zip
	zip -r pokerStats-cfr.zip \
		checkpoints/cfr/ \
		-x "*/__pycache__/*"
	@echo ""
	@echo "  ✓ pokerStats-cfr.zip (upload this to GPU instance before ppo-*)"
	@ls -lh pokerStats-cfr.zip

# zip-ppo: just the PPO network (download after GPU step)
zip-ppo:
	@rm -f pokerStats-ppo.zip
	zip -r pokerStats-ppo.zip \
		checkpoints/*.pt \
		-x "*/__pycache__/*"
	@echo ""
	@echo "  ✓ pokerStats-ppo.zip (trained network, ready to deploy)"
	@ls -lh pokerStats-ppo.zip

count_lines:
	@find ./ -name '*.py' -exec  wc -l {} \; | sort -n| awk \
        '{printf "%4s %s\n", $$1, $$2}{s+=$$0}END{print s}'
	@echo ''
	@find ./scripts -name '*-*' -exec  wc -l {} \; | sort -n| awk \
		        '{printf "%4s %s\n", $$1, $$2}{s+=$$0}END{print s}'
	@echo ''
	@find ./tests -name '*.py' -exec  wc -l {} \; | sort -n| awk \
        '{printf "%4s %s\n", $$1, $$2}{s+=$$0}END{print s}'
	@echo ''

# ----------------------------------
#      UPLOAD PACKAGE TO PYPI
# ----------------------------------

PYPI_USERNAME=<AUTHOR>
build:
	@python setup.py sdist bdist_wheel

pypi_test:
	@twine upload -r testpypi dist/* -u $(PYPI_USERNAME)

pypi:
	@twine upload dist/* -u $(PYPI_USERNAME)

# ----------------------------------
#      TRAIN MODEL
# ----------------------------------

# project id - replace with your GCP project id
PROJECT_ID=pokerStats

# bucket
BUCKET_NAME=pokerStats

# training folder
BUCKET_TRAINING_FOLDER=data

# training params, choose your region from https://cloud.google.com/storage/docs/locations#available_locations
REGION=europe-west1

# app environment
PYTHON_VERSION=3.7

FRAMEWORK=scikit-learn

RUNTIME_VERSION=2.2

# package params
PACKAGE_NAME=pokerStats

FILENAME=trainer

JOB_DIR=gs://pokerStats

MACHINE=config.yaml

MACHINE_GPU=config-gpu.yaml

set_project:
	@gcloud config set project ${PROJECT_ID}

create_bucket:
	@gsutil mb -l ${REGION} -p ${PROJECT_ID} gs://${BUCKET_NAME}

run_locally:
	python -m pokerStats.trainer

##### Job - - - - - - - - - - - - - - - - - - - - - - - - -

JOB_NAME=pokerStats_$(shell date +'%Y%m%d_%H%M%S')

gcp_submit_training:
	gcloud ai-platform jobs submit training ${JOB_NAME} \
		--job-dir gs://${BUCKET_NAME}/${BUCKET_TRAINING_FOLDER} \
		--package-path ${PACKAGE_NAME} \
		--module-name ${PACKAGE_NAME}.${FILENAME} \
		--python-version=${PYTHON_VERSION} \
		--runtime-version=${RUNTIME_VERSION} \
		--region ${REGION} \
		--config ${MACHINE} \
		--job-dir ${JOB_DIR} \
		--stream-logs

gcp_submit_training_gpu:
	gcloud ai-platform jobs submit training ${JOB_NAME} \
		--job-dir gs://${BUCKET_NAME}/${BUCKET_TRAINING_FOLDER} \
		--package-path ${PACKAGE_NAME} \
		--module-name ${PACKAGE_NAME}.${FILENAME} \
		--python-version=${PYTHON_VERSION} \
		--runtime-version=${RUNTIME_VERSION} \
		--region ${REGION} \
		--config ${MACHINE_GPU} \
		--stream-logs

# ----------------------------------
#      RUN API
# ----------------------------------

api_run:
	python app.py
