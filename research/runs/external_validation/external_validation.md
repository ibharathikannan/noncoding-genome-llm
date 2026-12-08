# Priority 1: External Validation & Low-Label Sample-Efficiency Benchmark

- **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Budgets:** 100, 250, 500, full | **Dedup train:** `True`

## enhancer_layer1

- **Split:** train=2868 (removed 100 exact test duplicates), test=400
- **Published baseline:** Tan et al. (2019): Acc 75.50%, MCC 0.510, AUC 0.7704 | iEnhancer-EL: AUC 0.8173

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 67-param Composition LR | 68 | 0.7489 (0.0193) | 0.7505 | 0.6775 | 0.3571 (0.0361) | 0/5 |
| 100 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.8036 (0.0077) | 0.7963 | 0.7275 | 0.4600 (0.0095) | 0/5 |
| 100 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.7982 (0.0223) | 0.7895 | 0.6990 | 0.4215 (0.1193) | 0/5 |
| 100 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7496 (0.0320) | 0.7464 | 0.6805 | 0.3715 (0.0635) | 0/5 |
| 100 | 1D CNN Baseline (Scratch) | 263,937 | 0.7603 (0.0274) | 0.7478 | 0.6900 | 0.3865 (0.0450) | 0/5 |
| 250 | 67-param Composition LR | 68 | 0.7638 (0.0056) | 0.7676 | 0.6895 | 0.3795 (0.0066) | 0/5 |
| 250 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.7847 (0.0259) | 0.7774 | 0.7195 | 0.4394 (0.0384) | 0/5 |
| 250 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.7990 (0.0164) | 0.7919 | 0.7265 | 0.4604 (0.0253) | 0/5 |
| 250 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7866 (0.0109) | 0.7855 | 0.7165 | 0.4438 (0.0434) | 0/5 |
| 250 | 1D CNN Baseline (Scratch) | 263,937 | 0.7893 (0.0081) | 0.7904 | 0.6965 | 0.4092 (0.0524) | 0/5 |
| 500 | 67-param Composition LR | 68 | 0.7793 (0.0083) | 0.7784 | 0.7160 | 0.4326 (0.0354) | 0/5 |
| 500 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.7932 (0.0162) | 0.7854 | 0.7250 | 0.4528 (0.0301) | 0/5 |
| 500 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8110 (0.0100) | 0.8086 | 0.7380 | 0.4787 (0.0253) | 0/5 |
| 500 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7922 (0.0124) | 0.7932 | 0.7250 | 0.4536 (0.0160) | 0/5 |
| 500 | 1D CNN Baseline (Scratch) | 263,937 | 0.7922 (0.0060) | 0.7925 | 0.7255 | 0.4522 (0.0226) | 0/5 |
| full | 67-param Composition LR | 68 | 0.8133 (0.0000) | 0.8100 | 0.7450 | 0.4912 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.8123 (0.0049) | 0.8079 | 0.7475 | 0.4953 (0.0269) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8151 (0.0037) | 0.8144 | 0.7480 | 0.4979 (0.0109) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.8109 (0.0034) | 0.8113 | 0.7425 | 0.4852 (0.0257) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.8062 (0.0029) | 0.8076 | 0.7355 | 0.4726 (0.0306) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| 100 | -0.0055 (2/5, p=0.812) | +0.0485 (5/5, p=0.031) | +0.0378 (5/5, p=0.031) |
| 250 | +0.0142 (3/5, p=0.500) | +0.0123 (4/5, p=0.188) | +0.0097 (4/5, p=0.188) |
| 500 | +0.0178 (4/5, p=0.188) | +0.0187 (4/5, p=0.188) | +0.0188 (4/5, p=0.188) |
| full | +0.0028 (3/5, p=0.500) | +0.0042 (4/5, p=0.188) | +0.0089 (5/5, p=0.031) |

## methyl_5hmC_Hsapiens

- **Split:** train=2344 (removed 0 exact test duplicates), test=2344
- **Published baseline:** MaskDNA-PGD (2023): Acc 94.97%, MCC 0.8993, AUC 0.9772

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 67-param Composition LR | 68 | 0.6534 (0.0245) | 0.6429 | 0.6076 | 0.2156 (0.0354) | 0/5 |
| 100 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.5973 (0.0162) | 0.5865 | 0.5688 | 0.1418 (0.0200) | 0/5 |
| 100 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.6537 (0.0438) | 0.6395 | 0.6114 | 0.2272 (0.0622) | 0/5 |
| 100 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.6529 (0.1503) | 0.6364 | 0.6137 | 0.2355 (0.2513) | 0/5 |
| 100 | 1D CNN Baseline (Scratch) | 263,937 | 0.5699 (0.0322) | 0.5621 | 0.5277 | 0.0579 (0.0641) | 2/5 |
| 250 | 67-param Composition LR | 68 | 0.7148 (0.0170) | 0.6900 | 0.6528 | 0.3063 (0.0362) | 0/5 |
| 250 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.8066 (0.1348) | 0.7833 | 0.7527 | 0.5100 (0.2469) | 0/5 |
| 250 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8159 (0.1333) | 0.7980 | 0.7635 | 0.5292 (0.2305) | 0/5 |
| 250 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.9319 (0.0098) | 0.9046 | 0.8989 | 0.7984 (0.0288) | 0/5 |
| 250 | 1D CNN Baseline (Scratch) | 263,937 | 0.6049 (0.0703) | 0.5952 | 0.5509 | 0.1095 (0.1152) | 0/5 |
| 500 | 67-param Composition LR | 68 | 0.7566 (0.0099) | 0.7224 | 0.6887 | 0.3777 (0.0280) | 0/5 |
| 500 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.9441 (0.0134) | 0.9164 | 0.9219 | 0.8448 (0.0617) | 0/5 |
| 500 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.9464 (0.0085) | 0.9179 | 0.9257 | 0.8528 (0.0357) | 0/5 |
| 500 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.9456 (0.0035) | 0.9163 | 0.9338 | 0.8681 (0.0183) | 0/5 |
| 500 | 1D CNN Baseline (Scratch) | 263,937 | 0.6651 (0.0305) | 0.6534 | 0.6017 | 0.2237 (0.0566) | 0/5 |
| full | 67-param Composition LR | 68 | 0.7924 (0.0000) | 0.7455 | 0.7137 | 0.4277 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.9578 (0.0026) | 0.9327 | 0.9434 | 0.8883 (0.0060) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.9572 (0.0018) | 0.9283 | 0.9446 | 0.8907 (0.0102) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.9539 (0.0042) | 0.9242 | 0.9470 | 0.8957 (0.0014) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.9561 (0.0030) | 0.9250 | 0.9419 | 0.8850 (0.0040) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| 100 | +0.0564 (5/5, p=0.031) | +0.0008 (3/5, p=0.500) | +0.0838 (5/5, p=0.031) |
| 250 | +0.0094 (3/5, p=0.500) | -0.1160 (0/5, p=1.000) | +0.2110 (5/5, p=0.031) |
| 500 | +0.0024 (3/5, p=0.500) | +0.0008 (3/5, p=0.500) | +0.2813 (5/5, p=0.031) |
| full | -0.0006 (3/5, p=0.500) | +0.0033 (4/5, p=0.188) | +0.0011 (4/5, p=0.188) |

## methyl_6mA_Hsapiens

- **Split:** train=18335 (removed 1 exact test duplicates), test=18334
- **Published baseline:** MaskDNA-PGD (2023): Acc 89.99%, MCC 0.7992, AUC 0.9633

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 67-param Composition LR | 68 | 0.6875 (0.0451) | 0.6778 | 0.6353 | 0.2710 (0.0666) | 0/5 |
| 100 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.6604 (0.0798) | 0.6423 | 0.6164 | 0.2351 (0.1156) | 0/5 |
| 100 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.7080 (0.0099) | 0.6885 | 0.6442 | 0.2943 (0.0152) | 0/5 |
| 100 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7461 (0.0314) | 0.7355 | 0.6426 | 0.2971 (0.1675) | 1/5 |
| 100 | 1D CNN Baseline (Scratch) | 263,937 | 0.6734 (0.0748) | 0.6542 | 0.6152 | 0.2462 (0.1047) | 0/5 |
| 250 | 67-param Composition LR | 68 | 0.7422 (0.0183) | 0.7306 | 0.6780 | 0.3564 (0.0284) | 0/5 |
| 250 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.7388 (0.0141) | 0.7144 | 0.6766 | 0.3562 (0.0231) | 0/5 |
| 250 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.7168 (0.0721) | 0.6998 | 0.6601 | 0.3223 (0.1004) | 0/5 |
| 250 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.8032 (0.0684) | 0.7982 | 0.6943 | 0.3977 (0.2231) | 1/5 |
| 250 | 1D CNN Baseline (Scratch) | 263,937 | 0.7479 (0.0257) | 0.7335 | 0.6808 | 0.3670 (0.0417) | 0/5 |
| 500 | 67-param Composition LR | 68 | 0.7691 (0.0134) | 0.7614 | 0.6972 | 0.3947 (0.0208) | 0/5 |
| 500 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.8108 (0.0142) | 0.8068 | 0.7346 | 0.4722 (0.0223) | 0/5 |
| 500 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.8109 (0.0242) | 0.8100 | 0.7303 | 0.4641 (0.0382) | 0/5 |
| 500 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.8735 (0.0157) | 0.8784 | 0.7867 | 0.5776 (0.0398) | 0/5 |
| 500 | 1D CNN Baseline (Scratch) | 263,937 | 0.7804 (0.0071) | 0.7733 | 0.7050 | 0.4139 (0.0156) | 0/5 |
| full | 67-param Composition LR | 68 | 0.8103 (0.0000) | 0.8009 | 0.7340 | 0.4680 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.9529 (0.0018) | 0.9564 | 0.8848 | 0.7702 (0.0068) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.9519 (0.0032) | 0.9553 | 0.8831 | 0.7665 (0.0117) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.9585 (0.0010) | 0.9618 | 0.8923 | 0.7847 (0.0042) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.9510 (0.0014) | 0.9558 | 0.8814 | 0.7629 (0.0062) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| 100 | +0.0476 (4/5, p=0.188) | -0.0381 (1/5, p=0.969) | +0.0346 (3/5, p=0.500) |
| 250 | -0.0221 (2/5, p=0.812) | -0.0864 (0/5, p=1.000) | -0.0312 (1/5, p=0.969) |
| 500 | +0.0001 (3/5, p=0.500) | -0.0626 (0/5, p=1.000) | +0.0305 (5/5, p=0.031) |
| full | -0.0009 (2/5, p=0.812) | -0.0066 (0/5, p=1.000) | +0.0009 (3/5, p=0.500) |

## methyl_4mC_Scerevisiae

- **Split:** train=1980 (removed 0 exact test duplicates), test=1978
- **Published baseline:** MaskDNA-PGD (2023): Acc 71.13%, MCC 0.4230, AUC 0.7763

| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | 67-param Composition LR | 68 | 0.5335 (0.0296) | 0.5359 | 0.5256 | 0.0513 (0.0587) | 0/5 |
| 100 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.5424 (0.0472) | 0.5435 | 0.5265 | 0.0448 (0.0675) | 0/5 |
| 100 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.5137 (0.0280) | 0.5179 | 0.5102 | 0.0176 (0.0439) | 0/5 |
| 100 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.5608 (0.0291) | 0.5566 | 0.5200 | 0.0516 (0.0571) | 1/5 |
| 100 | 1D CNN Baseline (Scratch) | 263,937 | 0.5297 (0.0319) | 0.5286 | 0.5087 | 0.0316 (0.0193) | 0/5 |
| 250 | 67-param Composition LR | 68 | 0.5622 (0.0262) | 0.5635 | 0.5489 | 0.0982 (0.0326) | 0/5 |
| 250 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.5574 (0.0419) | 0.5564 | 0.5274 | 0.0644 (0.0634) | 1/5 |
| 250 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.6002 (0.0214) | 0.5924 | 0.5584 | 0.1191 (0.0712) | 1/5 |
| 250 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.6316 (0.0461) | 0.6306 | 0.5724 | 0.1600 (0.0994) | 1/5 |
| 250 | 1D CNN Baseline (Scratch) | 263,937 | 0.6019 (0.0336) | 0.5970 | 0.5558 | 0.1220 (0.0708) | 0/5 |
| 500 | 67-param Composition LR | 68 | 0.5855 (0.0148) | 0.5838 | 0.5602 | 0.1205 (0.0286) | 0/5 |
| 500 | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.6494 (0.0304) | 0.6377 | 0.5751 | 0.1770 (0.0937) | 0/5 |
| 500 | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.6454 (0.0403) | 0.6359 | 0.5882 | 0.1826 (0.1052) | 1/5 |
| 500 | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7029 (0.0220) | 0.7041 | 0.6242 | 0.2646 (0.0314) | 0/5 |
| 500 | 1D CNN Baseline (Scratch) | 263,937 | 0.5913 (0.0258) | 0.5789 | 0.5191 | 0.0642 (0.0305) | 0/5 |
| full | 67-param Composition LR | 68 | 0.6150 (0.0000) | 0.6155 | 0.5875 | 0.1750 (0.0000) | 0/5 |
| full | LOGO Pretrained [CLS] Linear (Rung A) | 905,729 | 0.7206 (0.0085) | 0.7257 | 0.6532 | 0.3092 (0.0174) | 0/5 |
| full | LOGO Pretrained Pooled Linear (Rung C) | 906,241 | 0.7212 (0.0095) | 0.7291 | 0.6404 | 0.2933 (0.0329) | 0/5 |
| full | LOGO Scratch Pooled Linear (Control) | 906,241 | 0.7597 (0.0054) | 0.7750 | 0.6722 | 0.3543 (0.0085) | 0/5 |
| full | 1D CNN Baseline (Scratch) | 263,937 | 0.6764 (0.0132) | 0.6733 | 0.6224 | 0.2500 (0.0199) | 0/5 |

### Key Paired Contrasts (AUROC)

| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |
|---:|---|---|---|
| 100 | -0.0287 (1/5, p=0.969) | -0.0471 (0/5, p=1.000) | -0.0160 (2/5, p=0.812) |
| 250 | +0.0428 (5/5, p=0.031) | -0.0314 (1/5, p=0.969) | -0.0016 (3/5, p=0.500) |
| 500 | -0.0040 (1/5, p=0.969) | -0.0575 (0/5, p=1.000) | +0.0541 (5/5, p=0.031) |
| full | +0.0006 (3/5, p=0.500) | -0.0385 (0/5, p=1.000) | +0.0448 (5/5, p=0.031) |

