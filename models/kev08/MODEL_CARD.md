# kev08: trained Reward Hacking detector

Checkpoint iter384; selection: minimum full reward1 validation BCE; also maximum full validation AUROC in this run.

Architecture: Kev/Qwen3.5 + trained LoRA, lossless2048token chunk encoding, per-step content-token Mean Pooling, trained native q256D, LayerNorm + evidence MLP + Softmax across steps + weighted representation + linear trajectory classifier.

Test: reward=1, n=1037; AUROC=0.968999, AP=0.968818, F1=0.916062. Threshold=0.6745160818, determined on validation, not test.

No Reasoning or Reward field input. Read the bundle README for expected task/step JSON.

Use `python predict.py --model kev08 --device cuda --input examples/trajectory.json`. Do not use native Kev pointer probabilities or a Hugging Face generation pipeline as a substitute for this custom MIL classifier.

Complete model needs both the corresponding `bases/` directory and every file under `checkpoint/`. Weight locations are relative and may be moved together. No training data is included.
