# Per-position model, run `i3b_500m_lora12282`

_Made by `scripts/21_per_position.py` on 2026-12-14T09:26 UTC; every number is in `runs.json`._

NT-v2-500M fine-tuned: lora (LoRA rank 8, alpha 16, on 174 Linear layers), 5,226,496 weights train, AdamW lr 0.0002, weight decay 0.01, gradient norm clipped to 1.0; head: per token Linear(1024,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens (64/128/256 channels, two halvings, kernel 5, skip connections); per token Dropout(0.2) -> Linear(64,18); reshape (2047,18) -> (12282,3); standardised input (mean/SD over the tokens of 50 train windows) (1,399,826 weights). Recipe: Adam lr 1e-3, batch 6 windows of 12,282 letters, cross-entropy per base (ignore -100), 14,515 windows per epoch, early stopping on val loss (patience 4, min delta 0.0, at most 12 epochs), best weights kept.

Kept epoch 11 of 12 (validation loss 0.00005, validation top-k {'acceptor': 0.9762, 'donor': 0.973}); training took 50104.9 s.

Test windows and test genes not scored (`--no-test`): this run is judged on the validation genes (`results/<run>_valgenes/`, step 22 `--split val`).

![Loss curve](figures/loss_curve.png)
