# Training curves of the per-position runs

_Made by `python scripts/30_training_curves.py` from the `history` list of every `results/<run>/runs.json` (the same list is in each run's checkpoint `head.pt`). Nothing was trained again._

Each figure: loss per epoch (left) and top-k per epoch (right); the dashed line is the epoch whose weights were kept. Validation = the chr2 validation windows of step 21. No test data is used.

- **train loss** is the mean over the epoch while the weights change (dropout on); **validation loss** is measured after the epoch (dropout off). So early on the validation loss can be below the train loss.
- **Top-k** here is over all letters of the validation windows (step 21). The reports' top-k is per gene (step 22), so the two numbers differ a little.
- **Train top-k** was not measured in runs before 22 Dec 2026 (last column).
- Losses were saved with 5 decimals, so low losses move in steps.

| run | model | epochs run | kept epoch | train loss (kept) | val loss (kept) | val top-k donors (kept) | val top-k acceptors (kept) | train loss (last) | val loss (last) | train top-k measured |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| [e1_ctx1998](e1_ctx1998.png) | NT-v2-50M, frozen + MLP head | 59 | 39 | 0.00076 | 0.00077 | 0.5630 | 0.4956 | 0.00074 | 0.00079 | no |
| [e1_ctx600](e1_ctx600.png) | NT-v2-50M, frozen + MLP head | 75 | 55 | 0.00101 | 0.00103 | 0.4124 | 0.3151 | 0.00099 | 0.00104 | no |
| [e1_ctx6000](e1_ctx6000.png) | NT-v2-50M, frozen + MLP head | 60 | 40 | 0.00065 | 0.00067 | 0.6303 | 0.5608 | 0.00062 | 0.00072 | no |
| [e2_mlp_big](e2_mlp_big.png) | NT-v2-50M, frozen + big MLP head | 45 | 25 | 0.00069 | 0.00070 | 0.6251 | 0.5648 | 0.00065 | 0.00073 | no |
| [e2_unet6000](e2_unet6000.png) | NT-v2-50M, frozen + U-Net head | 53 | 33 | 0.00035 | 0.00029 | 0.8267 | 0.8293 | 0.00033 | 0.00031 | no |
| [e3_full6000](e3_full6000.png) | NT-v2-50M, all weights fine-tuned + U-Net head | 16 | 11 | 0.00014 | 0.00018 | 0.9122 | 0.9132 | 0.00011 | 0.00020 | no |
| [e3_lora6000](e3_lora6000.png) | NT-v2-50M, LoRA + U-Net head | 16 | 11 | 0.00018 | 0.00018 | 0.9148 | 0.9106 | 0.00014 | 0.00020 | no |
| [e4_2b5_lora5994](e4_2b5_lora5994.png) | NT-2.5B, LoRA + U-Net head | 6 | 5 | 0.00014 | 0.00012 | 0.9474 | 0.9378 | 0.00011 | 0.00015 | no |
| [e4_2b5_unet5994](e4_2b5_unet5994.png) | NT-2.5B, frozen + U-Net head | 17 | 12 | 0.00018 | 0.00015 | 0.9299 | 0.9252 | 0.00017 | 0.00018 | no |
| [e4_500m_full6000](e4_500m_full6000.png) | NT-v2-500M, all weights fine-tuned + U-Net head | 11 | 7 | 0.00009 | 0.00011 | 0.9539 | 0.9527 | 0.00007 | 0.00011 | no |
| [e4_500m_unet6000](e4_500m_unet6000.png) | NT-v2-500M, frozen + U-Net head | 20 | 20 | 0.00017 | 0.00016 | 0.9349 | 0.9221 | 0.00017 | 0.00016 | no |
| [i3_500m_lora12282](i3_500m_lora12282.png) | NT-v2-500M, LoRA + U-Net head | 8 | 4 | 0.00010 | 0.00007 | 0.9605 | 0.9698 | 0.00008 | 0.00009 | no |
| [i3_500m_unet12282](i3_500m_unet12282.png) | NT-v2-500M, frozen + U-Net head | 7 | 2 | 0.00033 | 0.00020 | 0.9235 | 0.9169 | 0.00098 | 0.00045 | no |
| [i3b_500m_lora12282](i3b_500m_lora12282.png) | NT-v2-500M, LoRA + U-Net head | 12 | 11 | 0.00004 | 0.00005 | 0.9730 | 0.9762 | 0.00003 | 0.00005 | no |
| [i3b_500m_unet12282](i3b_500m_unet12282.png) | NT-v2-500M, frozen + U-Net head | 40 | 30 | 0.00009 | 0.00011 | 0.9432 | 0.9456 | 0.00009 | 0.00011 | no |
| [i4_500m_lora6000](i4_500m_lora6000.png) | NT-v2-500M, LoRA + U-Net head | 12 | 10 | 0.00006 | 0.00007 | 0.9702 | 0.9660 | 0.00004 | 0.00008 | no |
| [i4_500m_unet6000](i4_500m_unet6000.png) | NT-v2-500M, frozen + U-Net head | 40 | 36 | 0.00012 | 0.00015 | 0.9386 | 0.9250 | 0.00012 | 0.00015 | no |
| [i5b_500m_lora_letters6000](i5b_500m_lora_letters6000.png) | NT-v2-500M, LoRA + letter-level U-Net head | 12 | 10 | 0.00005 | 0.00007 | 0.9695 | 0.9653 | 0.00003 | 0.00007 | no |
| [i5b_500m_unetletters6000](i5b_500m_unetletters6000.png) | NT-v2-500M, frozen + letter-level U-Net head | 40 | 36 | 0.00010 | 0.00013 | 0.9390 | 0.9283 | 0.00010 | 0.00013 | no |
| [i6b_focal2_lora6000](i6b_focal2_lora6000.png) | NT-v2-500M, LoRA + U-Net head | 12 | 10 | 0.00002 | 0.00002 | 0.9695 | 0.9653 | 0.00001 | 0.00002 | no |
| [i6b_w155_lora6000](i6b_w155_lora6000.png) | NT-v2-500M, LoRA + U-Net head | 12 | 10 | 0.00017 | 0.00023 | 0.9691 | 0.9634 | 0.00011 | 0.00025 | no |
| [per_position](per_position.png) | NT-v2-50M, frozen + MLP head | 30 | 10 | 0.00571 | 0.00551 | 0.7082 | 0.6036 | 0.00543 | 0.00548 | no |
| [v2_500m_lora6000](v2_500m_lora6000.png) | NT-v2-500M, LoRA + U-Net head | 12 | 9 | 0.00009 | 0.00010 | 0.9572 | 0.9605 | 0.00007 | 0.00014 | no |
| [v3_500m_full6000_s1](v3_500m_full6000_s1.png) | NT-v2-500M, all weights fine-tuned + U-Net head | 7 | 3 | 0.00014 | 0.00009 | 0.9549 | 0.9507 | 0.00009 | 0.00009 | no |
| [v3_500m_full6000_s2](v3_500m_full6000_s2.png) | NT-v2-500M, all weights fine-tuned + U-Net head | 12 | 10 | 0.00009 | 0.00009 | 0.9580 | 0.9525 | 0.00006 | 0.00012 | no |
| [v3_500m_lora6000_s1](v3_500m_lora6000_s1.png) | NT-v2-500M, LoRA + U-Net head | 9 | 5 | 0.00011 | 0.00007 | 0.9638 | 0.9646 | 0.00010 | 0.00008 | no |
| [v3_500m_lora6000_s2](v3_500m_lora6000_s2.png) | NT-v2-500M, LoRA + U-Net head | 12 | 8 | 0.00008 | 0.00008 | 0.9625 | 0.9600 | 0.00007 | 0.00011 | no |
| [v3_500m_unet6000_s1](v3_500m_unet6000_s1.png) | NT-v2-500M, frozen + U-Net head | 20 | 20 | 0.00017 | 0.00014 | 0.9333 | 0.9237 | 0.00017 | 0.00014 | no |
| [v3_500m_unet6000_s2](v3_500m_unet6000_s2.png) | NT-v2-500M, frozen + U-Net head | 8 | 3 | 0.00027 | 0.00021 | 0.9258 | 0.9073 | 0.00034 | 0.00023 | no |

No figure: `e3_check_bf16` (no epochs (the head was only scored, not trained)).
