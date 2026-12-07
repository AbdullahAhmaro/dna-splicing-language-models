# V1: SpliceAI on all MANE genes of the test chromosomes

_Made by `scripts/25_spliceai_genes.py` on 2026-12-07T17:17 UTC; every number is in `genes.json`. Same genes and scoring as step 22._

SpliceAI-10k (spliceai 1.3.1, tensorflow 2.15.1), models spliceai1.h5, spliceai2.h5, spliceai3.h5, spliceai4.h5, spliceai5.h5, averaged. 3,546 genes, 47,282 blocks of 5,000 letters. SpliceAI trained on chromosomes 2, 4, 6, 8, 10-22, X, Y (as reported for SpliceAI; GENCODE, GRCh37). Peak offsets (SpliceAI minus our letter): {'acceptor': {'-3': 54, '-2': 1, '0': 35574, '1': 1, '2': 2, '3': 44}, 'donor': {'-3': 1, '-2': 1, '-1': 3, '0': 35653, '2': 1, '3': 4}}; columns moved by {'donor': 0, 'acceptor': 0}.

| genes | n | donors k | hits | top-k | 95% interval | acceptors k | hits | top-k | 95% interval |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| all test genes | 3,546 | 36,103 | 33,518 | 0.9284 | 0.9257–0.9312 | 36,103 | 33,556 | 0.9295 | 0.9266–0.9321 |
| chr1 + chr3 (SpliceAI did not train on them) | 2,886 | 29,913 | 27,720 | 0.9267 | 0.9234–0.9297 | 29,913 | 27,782 | 0.9288 | 0.9256–0.9318 |
| chr20 + chr21 (SpliceAI trained on them) | 660 | 6,190 | 5,798 | 0.9367 | 0.9306–0.9422 | 6,190 | 5,774 | 0.9328 | 0.9264–0.9388 |
| chr1 | 1,891 | 18,952 | 17,556 | 0.9263 | 0.9223–0.9303 | 18,952 | 17,607 | 0.929 | 0.9249–0.933 |
| chr3 | 995 | 10,961 | 10,164 | 0.9273 | 0.9224–0.9317 | 10,961 | 10,175 | 0.9283 | 0.9233–0.9327 |
| chr20 | 502 | 4,433 | 4,157 | 0.9377 | 0.9311–0.9445 | 4,433 | 4,136 | 0.933 | 0.9251–0.9405 |
| chr21 | 158 | 1,757 | 1,641 | 0.934 | 0.9226–0.9444 | 1,757 | 1,638 | 0.9323 | 0.9206–0.9435 |

Wrong top-k picks (groups as in step 22):

| type | wrong picks | other type | other tx | near motif | far motif, intron | far motif, exon | no motif |
|---|---:|---:|---:|---:|---:|---:|---:|
| acceptor | 2,547 | 1 | 1,343 | 397 | 573 | 233 | 0 |
| donor | 2,585 | 1 | 1,197 | 236 | 712 | 430 | 9 |
