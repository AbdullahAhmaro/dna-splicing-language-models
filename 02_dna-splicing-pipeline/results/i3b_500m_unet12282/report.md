# Per-position model, run `i3b_500m_unet12282`

_Made by `scripts/21_per_position.py` on 2026-12-13T19:00 UTC; every number is in `runs.json`._

NT-v2-500M frozen (no_grad in every step, weights unchanged); head: per token Linear(1024,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens (64/128/256 channels, two halvings, kernel 5, skip connections); per token Dropout(0.2) -> Linear(64,18); reshape (2047,18) -> (12282,3); standardised input (mean/SD over the tokens of 50 train windows) (1,399,826 weights). Recipe: Adam lr 1e-3, batch 6 windows of 12,282 letters, cross-entropy per base (ignore -100), 14,515 windows per epoch, early stopping on val loss (patience 10, min delta 0.0, at most 40 epochs), best weights kept.

Kept epoch 30 of 40 (validation loss 0.00011, validation top-k {'acceptor': 0.9456, 'donor': 0.9432}); training took 63023.1 s.

Test windows and test genes not scored (`--no-test`): this run is judged on the validation genes (`results/<run>_valgenes/`, step 22 `--split val`).

![Loss curve](figures/loss_curve.png)
