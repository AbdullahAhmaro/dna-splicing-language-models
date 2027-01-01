# Paired comparisons of runs on all test genes

_Made by `scripts/24_compare_runs.py`; one JSON file per comparison in this folder._

Each row: run B against run A on the same 3,546 test genes. Difference = B's top-k minus A's (pooled over genes). The 95% interval comes from 2,000 bootstrap samples of genes, with both runs scored on the same sample (paired). If the interval does not include 0, the difference is clear.

| B | A | donors: B − A | 95% | genes B more / fewer | acceptors: B − A | 95% | genes B more / fewer | verdict (donors / acceptors) |
|---|---|---:|---|---|---:|---|---|---|
| `e1_ctx1998` | `e1_ctx600` | +0.1206 | +0.1153 to +0.1257 | 2,071 / 422 | +0.1625 | +0.1574 to +0.1677 | 2,370 / 285 | better / better |
| `e1_ctx6000` | `e1_ctx600` | +0.1684 | +0.1627 to +0.1736 | 2,378 / 258 | +0.2052 | +0.1973 to +0.2119 | 2,615 / 184 | better / better |
| `e1_ctx600` | `per_position` | +0.0175 | +0.0134 to +0.0215 | 1,167 / 796 | +0.0049 | +0.0008 to +0.0088 | 985 / 963 | better / better |
| `e2_mlp_big` | `e1_ctx6000` | -0.0079 | -0.0111 to -0.0048 | 767 / 922 | -0.0034 | -0.0067 to +0.0000 | 801 / 906 | worse / no clear difference |
| `e2_unet6000` | `e1_ctx6000` | +0.1667 | +0.1625 to +0.1708 | 2,385 / 136 | +0.2318 | +0.2255 to +0.2385 | 2,664 / 71 | better / better |
| `e2_unet6000` | `e2_mlp_big` | +0.1746 | +0.1703 to +0.1791 | 2,426 / 125 | +0.2351 | +0.2297 to +0.2412 | 2,672 / 65 | better / better |
| `e2_unet6000` | `v1_spliceai` | -0.0674 | -0.0706 to -0.0642 | 312 / 1,664 | -0.0668 | -0.0701 to -0.0636 | 244 / 1,673 | worse / worse |
| `e2_unet6000` | `v1_spliceai` (chr1, chr3 only) | -0.0668 | -0.0702 to -0.0632 | 256 / 1,356 | -0.0659 | -0.0694 to -0.0622 | 206 / 1,352 | worse / worse |
| `e3_full6000` | `e2_unet6000` | +0.0639 | +0.0609 to +0.0669 | 1,686 / 237 | +0.0617 | +0.0588 to +0.0650 | 1,633 / 241 | better / better |
| `e3_full6000` | `e3_lora6000` | +0.0039 | +0.0017 to +0.0061 | 647 / 525 | +0.0024 | +0.0004 to +0.0046 | 630 / 546 | better / better |
| `e3_lora6000` | `e2_unet6000` | +0.0600 | +0.0570 to +0.0629 | 1,599 / 231 | +0.0593 | +0.0564 to +0.0624 | 1,583 / 225 | better / better |
| `e3_lora6000` | `v1_spliceai` | -0.0074 | -0.0101 to -0.0049 | 657 / 790 | -0.0075 | -0.0101 to -0.0049 | 593 / 801 | worse / worse |
| `e3_lora6000` | `v1_spliceai` (chr1, chr3 only) | -0.0070 | -0.0100 to -0.0040 | 552 / 649 | -0.0060 | -0.0089 to -0.0031 | 505 / 638 | worse / worse |
| `e4_2b5_lora5994` | `e2_unet6000` | +0.0889 | +0.0857 to +0.0921 | 1,984 / 112 | +0.0844 | +0.0812 to +0.0877 | 1,875 / 115 | better / better |
| `e4_2b5_lora5994` | `e4_2b5_unet5994` | +0.0137 | +0.0118 to +0.0158 | 705 / 301 | +0.0155 | +0.0135 to +0.0175 | 728 / 294 | better / better |
| `e4_2b5_lora5994` | `e4_500m_full6000` | -0.0032 | -0.0052 to -0.0011 | 466 / 558 | -0.0092 | -0.0112 to -0.0072 | 356 / 630 | worse / worse |
| `e4_2b5_lora5994` | `v2_500m_lora6000` | -0.0126 | -0.0144 to -0.0108 | 286 / 666 | -0.0157 | -0.0175 to -0.0138 | 252 / 727 | worse / worse |
| `e4_2b5_unet5994` | `e2_unet6000` | +0.0752 | +0.0721 to +0.0782 | 1,799 / 184 | +0.0689 | +0.0658 to +0.0721 | 1,717 / 216 | better / better |
| `e4_2b5_unet5994` | `e4_500m_full6000` | -0.0169 | -0.0192 to -0.0147 | 361 / 837 | -0.0247 | -0.0269 to -0.0225 | 259 / 941 | worse / worse |
| `e4_2b5_unet5994` | `e4_500m_unet6000` | -0.0064 | -0.0093 to -0.0033 | 425 / 666 | -0.0089 | -0.0117 to -0.0057 | 408 / 740 | worse / worse |
| `e4_500m_full6000` | `e3_full6000` | +0.0282 | +0.0258 to +0.0306 | 1,050 / 294 | +0.0319 | +0.0295 to +0.0342 | 1,081 / 240 | better / better |
| `e4_500m_full6000` | `e4_500m_unet6000` | +0.0105 | +0.0078 to +0.0134 | 644 / 415 | +0.0159 | +0.0129 to +0.0194 | 693 / 340 | better / better |
| `e4_500m_full6000` | `v1_spliceai` | +0.0247 | +0.0220 to +0.0274 | 1,124 / 385 | +0.0268 | +0.0244 to +0.0292 | 1,043 / 317 | better / better |
| `e4_500m_full6000` | `v1_spliceai` (chr1, chr3 only) | +0.0256 | +0.0221 to +0.0286 | 947 / 318 | +0.0281 | +0.0253 to +0.0309 | 874 / 251 | better / better |
| `e4_500m_unet6000` | `e2_unet6000` | +0.0815 | +0.0773 to +0.0853 | 1,925 / 168 | +0.0777 | +0.0734 to +0.0817 | 1,830 / 179 | better / better |
| `e4_500m_unet6000` | `e3_full6000` | +0.0177 | +0.0140 to +0.0209 | 943 / 425 | +0.0161 | +0.0118 to +0.0193 | 926 / 450 | better / better |
| `i12_ens_base` | `i12_s0_base+i12_s1_base+i12_s2_base` (validation genes, chr2) | +0.0062 | +0.0050 to +0.0076 | 273 / 98 | +0.0050 | +0.0039 to +0.0062 | 236 / 86 | better / better |
| `i12_ens_both` | `i12_ens_base` (validation genes, chr2) | +0.0047 | +0.0031 to +0.0063 | 96 / 33 | +0.0035 | +0.0021 to +0.0050 | 75 / 29 | better / better |
| `i12_ens_both` | `i12_s0_base+i12_s1_base+i12_s2_base` (validation genes, chr2) | +0.0109 | +0.0093 to +0.0126 | 328 / 73 | +0.0085 | +0.0070 to +0.0101 | 277 / 75 | better / better |
| `i12_ens_off` | `i12_ens_base` (validation genes, chr2) | +0.0007 | -0.0001 to +0.0015 | 22 / 12 | +0.0007 | -0.0001 to +0.0015 | 21 / 11 | no clear difference / no clear difference |
| `i12_ens_tok` | `i12_ens_base` (validation genes, chr2) | +0.0047 | +0.0031 to +0.0063 | 94 / 31 | +0.0038 | +0.0023 to +0.0052 | 77 / 27 | better / better |
| `i12_s0_both+i12_s1_both+i12_s2_both` | `i12_s0_base+i12_s1_base+i12_s2_base` (validation genes, chr2) | +0.0078 | +0.0065 to +0.0091 | 260 / 56 | +0.0059 | +0.0047 to +0.0072 | 217 / 62 | better / better |
| `i12_s0_both` | `i12_s0_base` (validation genes, chr2) | +0.0077 | +0.0060 to +0.0095 | 132 / 30 | +0.0058 | +0.0040 to +0.0077 | 117 / 38 | better / better |
| `i12_s0_off+i12_s1_off+i12_s2_off` | `i12_s0_base+i12_s1_base+i12_s2_base` (validation genes, chr2) | +0.0007 | +0.0001 to +0.0013 | 85 / 58 | +0.0011 | +0.0005 to +0.0017 | 76 / 41 | better / better |
| `i12_s0_off` | `i12_s0_base` (validation genes, chr2) | +0.0005 | -0.0004 to +0.0014 | 25 / 18 | +0.0008 | -0.0001 to +0.0018 | 32 / 20 | no clear difference / no clear difference |
| `i12_s0_tok+i12_s1_tok+i12_s2_tok` | `i12_s0_base+i12_s1_base+i12_s2_base` (validation genes, chr2) | +0.0072 | +0.0059 to +0.0085 | 248 / 60 | +0.0056 | +0.0043 to +0.0067 | 210 / 62 | better / better |
| `i12_s0_tok` | `i12_s0_base` (validation genes, chr2) | +0.0070 | +0.0052 to +0.0087 | 118 / 27 | +0.0059 | +0.0040 to +0.0077 | 120 / 41 | better / better |
| `i12_s1_both` | `i12_s1_base` (validation genes, chr2) | +0.0075 | +0.0056 to +0.0094 | 140 / 43 | +0.0060 | +0.0043 to +0.0078 | 112 / 33 | better / better |
| `i12_s1_off` | `i12_s1_base` (validation genes, chr2) | +0.0008 | -0.0001 to +0.0018 | 31 / 19 | +0.0013 | +0.0003 to +0.0022 | 33 / 15 | no clear difference / better |
| `i12_s1_tok` | `i12_s1_base` (validation genes, chr2) | +0.0072 | +0.0053 to +0.0092 | 134 / 39 | +0.0051 | +0.0035 to +0.0069 | 100 / 33 | better / better |
| `i12_s2_both` | `i12_s2_base` (validation genes, chr2) | +0.0083 | +0.0064 to +0.0102 | 138 / 25 | +0.0059 | +0.0044 to +0.0076 | 105 / 28 | better / better |
| `i12_s2_off` | `i12_s2_base` (validation genes, chr2) | +0.0007 | -0.0004 to +0.0018 | 38 / 28 | +0.0012 | +0.0003 to +0.0021 | 30 / 14 | no clear difference / better |
| `i12_s2_tok` | `i12_s2_base` (validation genes, chr2) | +0.0074 | +0.0056 to +0.0092 | 125 / 25 | +0.0056 | +0.0040 to +0.0073 | 105 / 31 | better / better |
| `i3_500m_lora12282` | `v2_500m_lora6000` (validation genes, chr2) | +0.0011 | -0.0016 to +0.0036 | 150 / 139 | +0.0001 | -0.0025 to +0.0026 | 140 / 142 | no clear difference / no clear difference |
| `i3b_500m_lora12282` | `i4_500m_lora6000` (any GENCODE transcript) (validation genes, chr2) | +0.0028 | +0.0011 to +0.0044 | 74 / 39 | +0.0025 | +0.0009 to +0.0040 | 69 / 40 | better / better |
| `i3b_500m_lora12282` | `i4_500m_lora6000` (validation genes, chr2) | +0.0045 | +0.0025 to +0.0064 | 111 / 55 | +0.0033 | +0.0014 to +0.0051 | 114 / 71 | better / better |
| `i3b_500m_unet12282` | `i4_500m_unet6000` (validation genes, chr2) | +0.0110 | +0.0082 to +0.0137 | 198 / 79 | +0.0113 | +0.0077 to +0.0147 | 203 / 87 | better / better |
| `i4_500m_lora6000` | `i12_s0_base+i12_s1_base+i12_s2_base` (validation genes, chr2) | +0.0095 | +0.0077 to +0.0113 | 312 / 97 | +0.0058 | +0.0042 to +0.0074 | 255 / 108 | better / better |
| `i4_500m_lora6000` | `lc50_500m_lora6000` (validation genes, chr2) | +0.0053 | +0.0032 to +0.0073 | 125 / 58 | +0.0058 | +0.0037 to +0.0079 | 148 / 69 | better / better |
| `i4_500m_lora6000` | `v2_500m_lora6000` (any GENCODE transcript) (validation genes, chr2) | +0.0058 | +0.0041 to +0.0076 | 123 / 46 | +0.0044 | +0.0026 to +0.0060 | 101 / 44 | better / better |
| `i4_500m_lora6000` | `v2_500m_lora6000` (validation genes, chr2) | +0.0075 | +0.0052 to +0.0096 | 157 / 61 | +0.0059 | +0.0039 to +0.0080 | 145 / 66 | better / better |
| `i4_500m_unet6000` | `lc50_500m_unet6000` (validation genes, chr2) | +0.0032 | +0.0010 to +0.0054 | 114 / 78 | +0.0058 | +0.0036 to +0.0080 | 121 / 58 | better / better |
| `i5b_500m_lora_letters6000` | `i4_500m_lora6000` (any GENCODE transcript) (validation genes, chr2) | +0.0006 | -0.0008 to +0.0020 | 52 / 43 | -0.0011 | -0.0025 to +0.0002 | 37 / 51 | no clear difference / no clear difference |
| `i5b_500m_lora_letters6000` | `i4_500m_lora6000` (validation genes, chr2) | +0.0011 | -0.0006 to +0.0026 | 67 / 53 | -0.0018 | -0.0035 to -0.0002 | 51 / 76 | no clear difference / worse |
| `i5b_500m_unetletters6000` | `i4_500m_unet6000` (validation genes, chr2) | +0.0023 | +0.0003 to +0.0043 | 101 / 73 | +0.0027 | +0.0004 to +0.0050 | 98 / 77 | better / better |
| `i6b_focal2_lora6000` | `i4_500m_lora6000` (any GENCODE transcript) (validation genes, chr2) | -0.0005 | -0.0019 to +0.0009 | 40 / 46 | -0.0003 | -0.0015 to +0.0010 | 37 / 42 | no clear difference / no clear difference |
| `i6b_focal2_lora6000` | `i4_500m_lora6000` (validation genes, chr2) | -0.0004 | -0.0019 to +0.0011 | 57 / 62 | -0.0012 | -0.0028 to +0.0004 | 56 / 71 | no clear difference / no clear difference |
| `i6b_w155_lora6000` | `i4_500m_lora6000` (any GENCODE transcript) (validation genes, chr2) | -0.0001 | -0.0016 to +0.0013 | 51 / 55 | -0.0012 | -0.0025 to +0.0002 | 36 / 54 | no clear difference / no clear difference |
| `i6b_w155_lora6000` | `i4_500m_lora6000` (validation genes, chr2) | -0.0015 | -0.0032 to +0.0002 | 61 / 84 | -0.0024 | -0.0041 to -0.0007 | 55 / 88 | no clear difference / worse |
| `lc50_500m_lora6000` | `lc25_500m_lora6000` (validation genes, chr2) | +0.0072 | +0.0046 to +0.0098 | 176 / 92 | +0.0072 | +0.0048 to +0.0099 | 155 / 74 | better / better |
| `lc50_500m_unet6000` | `lc25_500m_unet6000` (validation genes, chr2) | +0.0060 | +0.0037 to +0.0084 | 149 / 77 | +0.0064 | +0.0041 to +0.0088 | 147 / 65 | better / better |
| `v2_500m_lora6000+v3_500m_lora6000_s1+v3_500m_lora6000_s2` | `e3_lora6000` | +0.0407 | +0.0385 to +0.0431 | 1,482 / 340 | +0.0421 | +0.0400 to +0.0442 | 1,448 / 266 | better / better |
| `v2_500m_lora6000` | `e4_500m_full6000` | +0.0094 | +0.0075 to +0.0113 | 581 / 296 | +0.0065 | +0.0048 to +0.0082 | 492 / 296 | better / better |
| `v2_500m_lora6000` | `v1_spliceai` | +0.0341 | +0.0316 to +0.0366 | 1,276 / 264 | +0.0333 | +0.0309 to +0.0358 | 1,111 / 237 | better / better |
| `v2_500m_lora6000` | `v1_spliceai` (any GENCODE transcript) | +0.0200 | +0.0180 to +0.0224 | 823 / 232 | +0.0150 | +0.0128 to +0.0171 | 602 / 253 | better / better |
| `v2_500m_lora6000` | `v1_spliceai` (chr1, chr3 only) | +0.0347 | +0.0319 to +0.0376 | 1,061 / 219 | +0.0339 | +0.0311 to +0.0367 | 920 / 197 | better / better |
| `v2_500m_lora6000` | `v3_500m_full6000_s2` | +0.0049 | +0.0033 to +0.0066 | 454 / 321 | +0.0056 | +0.0039 to +0.0073 | 470 / 298 | better / better |
| `v2_500m_lora6000` | `v5_e4_500m_full6000` (any GENCODE transcript) | +0.0066 | +0.0051 to +0.0081 | 389 / 194 | +0.0044 | +0.0029 to +0.0059 | 341 / 212 | better / better |
| `v3_500m_full6000_s1` | `e4_500m_full6000` | +0.0000 | -0.0019 to +0.0018 | 456 / 484 | -0.0034 | -0.0052 to -0.0016 | 387 / 488 | no clear difference / worse |
| `v3_500m_full6000_s2` | `e4_500m_full6000` | +0.0045 | +0.0028 to +0.0062 | 491 / 349 | +0.0009 | -0.0009 to +0.0027 | 430 / 400 | better / no clear difference |
| `v3_500m_full6000_s2` | `v5_e4_500m_full6000` (any GENCODE transcript) | +0.0034 | +0.0019 to +0.0048 | 344 / 237 | +0.0006 | -0.0008 to +0.0021 | 318 / 298 | better / no clear difference |
| `v3_500m_lora6000_s1` | `v2_500m_lora6000` | -0.0014 | -0.0030 to +0.0001 | 318 / 358 | +0.0020 | +0.0006 to +0.0034 | 334 / 271 | no clear difference / better |
| `v3_500m_lora6000_s1` | `v3_500m_full6000_s1` | +0.0081 | +0.0063 to +0.0099 | 557 / 289 | +0.0119 | +0.0102 to +0.0136 | 574 / 201 | better / better |
| `v3_500m_lora6000_s1` | `v3_500m_full6000_s1` (any GENCODE transcript) | +0.0070 | +0.0056 to +0.0085 | 422 / 190 | +0.0083 | +0.0069 to +0.0097 | 396 / 136 | better / better |
| `v3_500m_lora6000_s2` | `v2_500m_lora6000` | -0.0009 | -0.0024 to +0.0006 | 334 / 365 | +0.0020 | +0.0005 to +0.0035 | 340 / 281 | no clear difference / better |
| `v3_500m_lora6000_s2` | `v3_500m_full6000_s2` | +0.0040 | +0.0023 to +0.0058 | 448 / 335 | +0.0076 | +0.0061 to +0.0091 | 466 / 235 | better / better |
| `v3_500m_lora6000_s2` | `v3_500m_full6000_s2` (any GENCODE transcript) | +0.0035 | +0.0021 to +0.0051 | 327 / 224 | +0.0053 | +0.0039 to +0.0067 | 331 / 170 | better / better |
| `v3_500m_unet6000_s1` | `e4_500m_unet6000` | +0.0049 | +0.0033 to +0.0066 | 382 / 241 | -0.0008 | -0.0025 to +0.0007 | 265 / 277 | better / no clear difference |
| `v3_500m_unet6000_s2` | `e4_500m_unet6000` | -0.0066 | -0.0107 to -0.0033 | 276 / 386 | -0.0120 | -0.0141 to -0.0100 | 174 / 505 | worse / worse |
| `v5_e4_500m_full6000` | `v1_spliceai` (any GENCODE transcript) | +0.0134 | +0.0111 to +0.0158 | 745 / 327 | +0.0106 | +0.0085 to +0.0127 | 561 / 318 | better / better |
| `v5_e4_500m_full6000` | `v1_spliceai` (chr1, chr3 only) (any GENCODE transcript) | +0.0147 | +0.0119 to +0.0174 | 649 / 270 | +0.0119 | +0.0096 to +0.0143 | 490 / 259 | better / better |
