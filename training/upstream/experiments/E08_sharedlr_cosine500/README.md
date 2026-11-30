# E08: single shared learning rate, cosine500
Latest human instruction: pause E07 three Chunk arms; train independent Entmax/Softmax/uniform-mean arms, all trainable modules at the same learning rate, roughly500 optimizer iterations.

Only changes: one optimizer group (LoRA + native q + trainable MIL), LR1e-4 ->1e-6 by cosine over500 updates, maximum500, no early stopping before500. Initialize from the same original published LoRA/q and identical fresh head seed20261102 as E07, never from its paused checkpoint. Old E07 results and resumes remain untouched; old checkpoint-test evaluator may continue.

Unchanged: reward1-only train5127, validation1035, historical test1037; original split/labels, No Reasoning/no reward input; lossless Chunk2048, per-step mean pooling, q trainable, base frozen, batch48, physical chunk microbatch16/gradient replay, AdamW weight_decay.01, clip1, BCE, method architecture and seed. Fixed validation subset16 everyiter diagnostic only, full validation every128 and at final500 for checkpoint selection; thresholds from validation only. Checkpoint every25 through500. Three independent workers share GPU, not weights or RNG. No token-consuming Codex heartbeat.

`protocol.json` is immutable run identity. `shared_lr.py` defines the only optimizer group and cosine function; `training_steps.jsonl` records one actual `lr` and `optimizer_groups=1`. At update0 (logged iter1) LR1e-4; at update499 (iter500) LR1e-6.

Remote commands from `/home/xsy/Research/kev/blackbox_kev08`:
```
/home/xsy/Research/kev/.venv/bin/python experiments/E08_sharedlr_cosine500/audit.py
/home/xsy/Research/kev/.venv/bin/python experiments/E08_sharedlr_cosine500/smoke.py
nohup /home/xsy/Research/kev/.venv/bin/python experiments/E08_sharedlr_cosine500/run_queue.py > experiments/E08_sharedlr_cosine500/queue.log 2>&1 < /dev/null &
```
Reports: `report/index.html`, `report/E08_reward1_ablation.pdf`, CSV/JSON, natural-log train/validation loss againstiter, actual unified LR. No128-update train-average curve. Final tests use validation-BCE-selected checkpoints after all3 finish; historical reused test is exploratory and never controls training. No independent certified dev set exists.
