# Per-position model, run `i5b_500m_unetletters6000`

_Made by `scripts/21_per_position.py` on 2026-12-14T07:23 UTC; every number is in `runs.json`._

NT-v2-500M frozen (no_grad in every step, weights unchanged); head: per token Linear(1024,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens (64/128/256 channels, two halvings, kernel 5, skip connections); per token Dropout(0.2) -> Linear(64,18); plus, per letter: the U-Net's token output, the letter (one-hot) and its place in the token -> Conv1d(kernel 9, 32) -> GELU -> Conv1d(3), added (I5); reshape (1000,18) -> (6000,3); standardised input (mean/SD over the tokens of 102 train windows) (1,421,269 weights). Recipe: Adam lr 1e-3, batch 13 windows of 6,000 letters, cross-entropy per base (ignore -100), 29,713 windows per epoch, early stopping on val loss (patience 10, min delta 0.0, at most 40 epochs), best weights kept.

Kept epoch 36 of 40 (validation loss 0.00013, validation top-k {'acceptor': 0.9283, 'donor': 0.939}); training took 41206.5 s.

Test windows and test genes not scored (`--no-test`): this run is judged on the validation genes (`results/<run>_valgenes/`, step 22 `--split val`).

![Loss curve](figures/loss_curve.png)
