# Structural Break Autoresearch

This is an experiment to have the LLM autonomously research and optimize structural break detection models without human intervention.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: advise a tag based on the date.
2. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, feature extraction initialization, train/val split (StratifiedGroupKFold), and evaluation metric. Do not modify.
   - `train.py` — the file you modify. It contains the feature engineering, LightGBM, XGBoost, CatBoost modeling, and ensemble logic.
3. **Verify dataset cache**: Ensure `_cache/dataset.pkl` exists. If not, run `python prepare.py`.
4. **Initialize results**: Reset or initialize `results.tsv` with the header row.
5. **Confirm and go**: Confirm setup looks good, then kick off the endless loop!

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs locally using CPU algorithms (and GPU if supported by the models). The training script `train.py` should execute reasonably quickly (around 2-3 minutes).

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: adding interaction features, tuning GBDT hyperparameters (learning rate, depth, sampling), adjusting ensemble weights, changing the meta-learner, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It controls the fixed evaluation framework and the strict data splits to prevent leakage.
- Add external dependencies outside of what's provided.
- Discard the OOF logic unless rewriting it entirely, because OOF predictions are critical for the meta-learner.

**The goal is simple: maximize `val_auc`.** 
You are evaluating the area under the ROC curve on the validation fold. The only constraint is to prevent code from crashing and to prevent training times from ballooning excessively.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. An improvement of ~0 but much simpler code? Keep it.

**The first run**: Your very first run should always be to establish the baseline, so run `python train.py` as is.

## Output format

Once the script finishes it prints a summary like this:

```text
---
val_auc:          0.721599
lgb_auc:          0.719066
xgb_auc:          0.723602
cb_auc:           0.706475
meta_auc:         0.720263
blend_method:     blend(LGB=0.50,XGB=0.20,CB=0.30)
training_seconds: 163.4
total_seconds:    163.4
num_features:     215
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```tsv
commit	val_auc	training_seconds	status	description
```

1. **commit** or **exp_id**: (e.g. `exp4` or short git hash)
2. **val_auc** achieved (e.g. 0.721599) — use 0.000000 for crashes
3. **training_seconds** 
4. **status**: `keep`, `discard`, or `crash`
5. **description**: a short text description of what this experiment tried

Example:
```tsv
commit	val_auc	training_seconds	status	description
exp1	0.719533	118.0	keep	baseline
exp2	0.719524	105.0	discard	reduced LGBM lr to 0.02 and num_leaves to 31
exp3	0.721599	163.4	keep	tuned LightGBM subsample and colsample_bytree to 0.7
```

## The experiment loop

You act as an autonomous researcher running endlessly. 

LOOP FOREVER:

1. Tune `train.py` with an experimental idea by directly modifying the code.
2. Run the experiment: `python train.py` via your execution tools. To prevent your IDE from blocking you with security prompts, avoid piping output to a file and avoid `git` commands if strictly prompted.
3. Read out the results from standard output.
4. Record the outcome in `results.tsv`.
5. **Evaluate**: If `val_auc` improved (HIGHER is better), "advance" by saving your changes (e.g., backing up a known good script `train.py.best`).
6. If `val_auc` is equal or worse, discard the change and revert back to your previous best state.

**Crashes**: If a run crashes, look at the stack trace. Fix obvious bugs. If the idea itself is broken, discard it, log "crash", restore the backup, and attempt something else.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. The user might have stepped away and expects you to continue working *indefinitely* until they intervene. You are autonomous. Read the models, combine features, and iterate.
