# Per-position model on all MANE genes of the validation chromosome (chr2)

_Made by `scripts/22_per_position_genes.py` on 2026-12-11T13:03 UTC; every number is in `genes.json`._

Head: `data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled12282_80_20/i3_500m_unet12282/head.pt`, epoch 2 (kept by step 21, not retrained). 1,175 genes scored, 15,353 windows of 12,282 bases (every 6,141 bases; each base from the window where it is most central). Skipped: 3 with letters other than A/C/G/T, 0 too close to a chromosome end.

## Top-k over genes (2-base tolerance; 95% interval from 2,000 bootstrap samples of genes)

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all validation genes | 1,175 | 14,220 | 13,363 | 0.9397 | 0.9284–0.9487 | 14,220 | 13,258 | 0.9323 | 0.9199–0.9424 |

## Top-k by gene length (all test genes; scored span = the transcript)

| length | genes | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| under 4 kb | 71 | 0.9426 | 0.9037–0.9727 | 0.9522 | 0.9219–0.9777 |
| 4-25 kb (as the 15 genes) | 387 | 0.9481 | 0.9376–0.9576 | 0.9424 | 0.93–0.9538 |
| 25-100 kb | 454 | 0.9481 | 0.9383–0.957 | 0.9392 | 0.928–0.9486 |
| 100 kb and over | 263 | 0.9287 | 0.9044–0.9466 | 0.9215 | 0.8959–0.9412 |

## Mistakes (all genes)

Wrong top-k picks, by what is there:

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 962 | 4 | 237 | 69 | 263 | 34 | 355 |
| donor | 857 | 6 | 232 | 28 | 317 | 54 | 220 |

other type = a true site of the other type; other tx = a splice site of another GENCODE transcript; near / far motif = GT after (donor) or AG before (acceptor), within 50 bases of a true site of that type, or farther (in an intron or an exon); no motif = neither.

Missed true sites, by the model's probability there (highest within 2 bases):

| type | missed | below 0.01 | 0.01-0.1 | 0.1 and above | without GT/AG |
|---|---:|---:|---:|---:|---:|
| acceptor | 962 | 591 | 142 | 229 | 21 |
| donor | 857 | 550 | 111 | 196 | 31 |

## V5: a pick on a real site of another GENCODE transcript counts as correct

The main score above counts only the MANE transcript's sites. Here a pick also counts if it is within 2 letters of a site of the same type of any GENCODE transcript.

| genes | n | donors: MANE top-k | any transcript | acceptors: MANE top-k | any transcript |
|---|---:|---:|---:|---:|---:|
| all validation genes | 1,175 | 0.9397 | 0.9558 (0.9444–0.9652) | 0.9323 | 0.9489 (0.937–0.9589) |
