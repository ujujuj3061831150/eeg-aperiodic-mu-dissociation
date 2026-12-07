# 统计结果总表（Statistical Summary — N = 137 Healthy Subjects）

所有统计值均直接由实测 CSV 程序化计算得出（配对双侧 t 检验 $p_t$ 与 Wilcoxon 符号秩检验 $p_w$），严禁跨队列硬比原始绝对值。

## 1. Phase 1：传感器 CSD 层双分离与 EMG 排雷（$N=137$）

| 指标与队列 | 样本量 | 条件 A 均值 ± SD | 条件 B 均值 ± SD | 差值 (B - A) | $t$ 值 | $p_t$ | $p_w$ | 来源 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| EEGBCI Mot 1/f Lat_exp (ME vs MI) | 109 | +0.0490 ± 0.1330 | +0.0261 ± 0.1107 | -0.0228 | -1.311 | 1.925e-01 | 8.457e-02 | `pilot_option1_eegbci.csv` |
| EEGBCI Mot Per_mu Lat (ME vs MI) | 109 | -0.0155 ± 0.0593 | -0.0459 ± 0.0761 | -0.0304 | -4.000 | 1.161e-04 | 5.104e-04 | `pilot_option1_eegbci.csv` |
| Chang2025 Mot 1/f Lat_exp (ME vs MI) | 28 | +0.0489 ± 0.0928 | -0.0086 ± 0.0742 | -0.0575 | -2.651 | 1.327e-02 | 6.060e-03 | `pilot_option1_chang2025.csv` |
| Chang2025 Mot Per_mu Lat (ME vs MI) | 28 | -0.0296 ± 0.0463 | -0.0451 ± 0.0506 | -0.0155 | -1.166 | 2.536e-01 | 3.386e-01 | `pilot_option1_chang2025.csv` |
| EEGBCI Contra Mot 1/f Exp [2-30Hz] (ME vs MI) | 109 | +0.6551 ± 0.5155 | +0.5402 ± 0.5246 | -0.1149 | -5.651 | 1.311e-07 | 4.625e-07 | `pilot_option1_eegbci.csv` |
| EEGBCI Temp EMG Ctrl 1/f Exp (ME vs MI) | 109 | +0.9556 ± 0.5619 | +0.7864 ± 0.6084 | -0.1692 | -5.151 | 1.176e-06 | 1.368e-06 | `pilot_option1_eegbci.csv` |

## 2. Phase 2：137 人 `fsaverage` 源空间解剖定位与 6 模态干预

| 指标与队列 | 样本量 | 对照/Ipsi 均值 ± SD | 目标/Contra 均值 ± SD | 差值 | $t$ 值 | $p_t$ | $p_w$ | 来源 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Combined ME S1 1/f (Ipsi vs Contra) | 137 | +0.7764 ± 0.4703 | +0.8803 ± 0.4505 | +0.1039 | +10.214 | 1.578e-18 | 3.868e-17 | `phase2_2_source_*.csv` |
| Combined MI S1 1/f (Ipsi vs Contra) | 137 | +0.7284 ± 0.5106 | +0.7600 ± 0.4998 | +0.0317 | +2.748 | 6.802e-03 | 1.196e-04 | `phase2_2_source_*.csv` |
| Combined ME vs MI S1 Lat_exp | 137 | +0.1039 ± 0.1191 | +0.0317 ± 0.1349 | -0.0722 | -4.522 | 1.322e-05 | 1.721e-06 | `phase2_2_source_*.csv` |
| Combined ME vs MI S1 Lat_mu | 137 | -0.0318 ± 0.0560 | -0.0448 ± 0.0650 | -0.0130 | -1.987 | 4.899e-02 | 4.993e-02 | `phase2_2_source_*.csv` |
| Combined ME M1 1/f (Ipsi vs Contra) | 137 | +0.8670 ± 0.4664 | +0.9398 ± 0.4742 | +0.0727 | +6.213 | 5.930e-09 | 9.610e-10 | `phase2_2_source_*.csv` |
| Combined MI M1 1/f (Ipsi vs Contra) | 137 | +0.7968 ± 0.5131 | +0.8141 ± 0.5147 | +0.0173 | +1.506 | 1.344e-01 | 2.552e-02 | `phase2_2_source_*.csv` |
| Combined ME vs MI M1 Lat_exp | 137 | +0.0727 ± 0.1370 | +0.0173 ± 0.1347 | -0.0554 | -3.392 | 9.092e-04 | 2.480e-04 | `phase2_2_source_*.csv` |
| Combined ME vs MI M1 Lat_mu | 137 | -0.0237 ± 0.0569 | -0.0400 ± 0.0678 | -0.0162 | -2.375 | 1.894e-02 | 8.410e-03 | `phase2_2_source_*.csv` |
| Combined ME SMA 1/f (Ipsi vs Contra) | 137 | +1.2277 ± 0.5574 | +1.2678 ± 0.5754 | +0.0401 | +2.550 | 1.190e-02 | 3.212e-03 | `phase2_2_source_*.csv` |
| Combined MI SMA 1/f (Ipsi vs Contra) | 137 | +1.1056 ± 0.6082 | +1.1373 ± 0.6070 | +0.0317 | +2.034 | 4.386e-02 | 1.775e-02 | `phase2_2_source_*.csv` |
| Combined ME vs MI SMA Lat_exp | 137 | +0.0401 ± 0.1843 | +0.0317 ± 0.1825 | -0.0084 | -0.406 | 6.854e-01 | 4.027e-01 | `phase2_2_source_*.csv` |
| Combined ME vs MI SMA Lat_mu | 137 | -0.0073 ± 0.0463 | -0.0217 ± 0.0539 | -0.0145 | -2.714 | 7.507e-03 | 1.436e-02 | `phase2_2_source_*.csv` |
| Combined ME PPC 1/f (Ipsi vs Contra) | 137 | +0.9002 ± 0.3613 | +0.9145 ± 0.3354 | +0.0143 | +1.732 | 8.557e-02 | 6.325e-02 | `phase2_2_source_*.csv` |
| Combined MI PPC 1/f (Ipsi vs Contra) | 137 | +0.8285 ± 0.3630 | +0.8295 ± 0.3655 | +0.0009 | +0.123 | 9.024e-01 | 6.054e-01 | `phase2_2_source_*.csv` |
| Combined ME vs MI PPC Lat_exp | 137 | +0.0143 ± 0.0966 | +0.0009 ± 0.0888 | -0.0134 | -1.480 | 1.411e-01 | 5.795e-02 | `phase2_2_source_*.csv` |
| Combined ME vs MI PPC Lat_mu | 137 | -0.0250 ± 0.0532 | -0.0292 ± 0.0555 | -0.0042 | -0.780 | 4.366e-01 | 4.003e-01 | `phase2_2_source_*.csv` |
| Combined ME Occ 1/f (Ipsi vs Contra) | 137 | +0.9829 ± 0.4183 | +0.9853 ± 0.4125 | +0.0024 | +0.308 | 7.582e-01 | 9.734e-01 | `phase2_2_source_*.csv` |
| Combined MI Occ 1/f (Ipsi vs Contra) | 137 | +0.9110 ± 0.4070 | +0.9034 ± 0.4121 | -0.0076 | -1.194 | 2.347e-01 | 1.584e-01 | `phase2_2_source_*.csv` |
| Combined ME vs MI Occ Lat_exp | 137 | +0.0024 ± 0.0902 | -0.0076 ± 0.0744 | -0.0100 | -1.105 | 2.709e-01 | 4.186e-01 | `phase2_2_source_*.csv` |
| Combined ME vs MI Occ Lat_mu | 137 | -0.0144 ± 0.0543 | -0.0072 ± 0.0532 | +0.0072 | +1.351 | 1.791e-01 | 2.625e-01 | `phase2_2_source_*.csv` |
| Chang2025 MI S1 1/f (Ipsi vs Contra) | 28 | +0.9134 ± 0.4253 | +0.9457 ± 0.4095 | +0.0322 | +2.311 | 2.868e-02 | 2.902e-03 | `phase2_2_source_chang2025.csv` |
| Chang2025 MI M1 1/f (Ipsi vs Contra) | 28 | +0.8706 ± 0.4851 | +0.8965 ± 0.4358 | +0.0259 | +1.025 | 3.143e-01 | 2.098e-01 | `phase2_2_source_chang2025.csv` |
| Chang2025 MI M1 Mu (Ipsi vs Contra) | 28 | +0.1465 ± 0.1866 | +0.0994 ± 0.1564 | -0.0470 | -5.135 | 2.120e-05 | 9.395e-06 | `phase2_2_source_chang2025.csv` |
| Chang2025 Image S1 1/f (Ipsi vs Contra) | 28 | +0.8454 ± 0.4126 | +0.8122 ± 0.4254 | -0.0332 | -1.113 | 2.756e-01 | 4.248e-01 | `phase2_2_source_chang2025.csv` |
| Chang2025 Image M1 1/f (Ipsi vs Contra) | 28 | +0.7694 ± 0.4750 | +0.7967 ± 0.4353 | +0.0273 | +0.671 | 5.080e-01 | 4.932e-01 | `phase2_2_source_chang2025.csv` |
| Chang2025 Image M1 Mu (Ipsi vs Contra) | 28 | +0.0091 ± 0.1152 | +0.0092 ± 0.1238 | +0.0001 | +0.013 | 9.899e-01 | 3.864e-01 | `phase2_2_source_chang2025.csv` |
| Chang2025 VR S1 1/f (Ipsi vs Contra) | 28 | +0.7382 ± 0.5343 | +0.7828 ± 0.5017 | +0.0446 | +1.466 | 1.543e-01 | 2.322e-02 | `phase2_2_source_chang2025.csv` |
| Chang2025 VR M1 1/f (Ipsi vs Contra) | 28 | +0.6199 ± 0.5519 | +0.6797 ± 0.5411 | +0.0599 | +1.666 | 1.074e-01 | 1.460e-02 | `phase2_2_source_chang2025.csv` |
| Chang2025 VR M1 Mu (Ipsi vs Contra) | 28 | +0.1499 ± 0.2016 | +0.1029 ± 0.1583 | -0.0470 | -3.168 | 3.792e-03 | 3.439e-03 | `phase2_2_source_chang2025.csv` |
| Chang2025 Aux S1 1/f (Ipsi vs Contra) | 28 | +0.8174 ± 0.3930 | +0.8820 ± 0.3403 | +0.0646 | +2.398 | 2.365e-02 | 1.673e-02 | `phase2_2_source_chang2025.csv` |
| Chang2025 Aux M1 1/f (Ipsi vs Contra) | 28 | +0.7752 ± 0.3603 | +0.8082 ± 0.3731 | +0.0329 | +1.327 | 1.958e-01 | 1.375e-01 | `phase2_2_source_chang2025.csv` |
| Chang2025 Aux M1 Mu (Ipsi vs Contra) | 28 | +0.0707 ± 0.1724 | +0.0403 ± 0.1322 | -0.0305 | -2.561 | 1.634e-02 | 5.338e-02 | `phase2_2_source_chang2025.csv` |
| Chang2025 ME S1 1/f (Ipsi vs Contra) | 28 | +0.9215 ± 0.3925 | +1.0298 ± 0.3721 | +0.1083 | +4.792 | 5.327e-05 | 2.764e-06 | `phase2_2_source_chang2025.csv` |
| Chang2025 ME M1 1/f (Ipsi vs Contra) | 28 | +0.8700 ± 0.4018 | +0.9938 ± 0.3965 | +0.1238 | +5.259 | 1.519e-05 | 5.677e-06 | `phase2_2_source_chang2025.csv` |
| Chang2025 ME M1 Mu (Ipsi vs Contra) | 28 | +0.0427 ± 0.1070 | +0.0118 ± 0.0976 | -0.0310 | -3.189 | 3.600e-03 | 2.234e-03 | `phase2_2_source_chang2025.csv` |

## 3. Phase 3：硬件去偏移连通性、时间动力学与状态依赖性

| 指标与队列 | 样本量 | A 均值 ± SD | B 均值 ± SD | 差值 | $t$ 值 | $p_t$ | $p_w$ | 来源 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| EEGBCI De-skewed S1-M1 Mu dwPLI (ME vs MI) | 109 | +0.1273 ± 0.1341 | +0.1573 ± 0.1575 | +0.0300 | +2.201 | 2.985e-02 | 4.204e-02 | `phase3_eegbci_closure.csv` |
| EEGBCI De-skewed SMA-M1 Beta dwPLI (ME vs MI) | 109 | +0.0511 ± 0.0644 | +0.0662 ± 0.0684 | +0.0151 | +2.645 | 9.391e-03 | 3.686e-03 | `phase3_eegbci_closure.csv` |
| EEGBCI De-skewed M1_inter Beta PSI (ME vs MI) | 109 | -0.0064 ± 0.0292 | +0.0041 ± 0.0337 | +0.0104 | +2.253 | 2.630e-02 | 3.908e-02 | `phase3_eegbci_closure.csv` |
| Chang2025 S1-M1 Mu dwPLI (ME vs MI) | 28 | +0.0972 ± 0.1094 | +0.1910 ± 0.1707 | +0.0937 | +4.575 | 9.534e-05 | 3.180e-05 | `phase2_2_source_chang2025.csv` |
| Chang2025 SMA-M1 Mu dwPLI (ME vs MI) | 28 | +0.0508 ± 0.0627 | +0.1083 ± 0.1086 | +0.0575 | +3.204 | 3.462e-03 | 1.065e-03 | `phase2_2_source_chang2025.csv` |
| EEGBCI Early->Late MI SMA Lat_exp | 109 | +0.0706 ± 0.1837 | +0.0180 ± 0.1623 | -0.0526 | -2.430 | 1.675e-02 | 2.115e-02 | `phase3_eegbci_closure.csv` |
| EEGBCI Late S1 Lat_exp (ME vs MI) | 109 | +0.0905 ± 0.1439 | +0.0448 ± 0.1502 | -0.0457 | -2.377 | 1.921e-02 | 3.546e-03 | `phase3_eegbci_closure.csv` |
| Chang2025 Late S1 Lat_exp (ME vs MI) | 28 | +0.0900 ± 0.1539 | +0.0055 ± 0.1046 | -0.0845 | -2.723 | 1.119e-02 | 1.026e-02 | `phase3_chang2025_closure.csv` |
| Chang2025 Aux S1 Lat_exp (Post vs 0) | 28 | +0.0000 ± 0.0000 | +0.0906 ± 0.1899 | +0.0906 | +2.525 | 1.773e-02 | 2.983e-02 | `phase3_chang2025_closure.csv` |
| EEGBCI PreMu Lo->Hi MI M1 Lat_mu | 109 | -0.0351 ± 0.0868 | -0.0465 ± 0.0762 | -0.0114 | -1.686 | 9.466e-02 | 5.470e-02 | `phase3_eegbci_closure.csv` |
| EEGBCI PreMu Lo->Hi ME M1 Lat_exp | 109 | +0.0778 ± 0.1841 | +0.0650 ± 0.1557 | -0.0128 | -0.595 | 5.528e-01 | 9.193e-01 | `phase3_eegbci_closure.csv` |

## 4. 关键相关性检验（Brain-Brain & Trait Prediction）

| 变量 X | 变量 Y | 样本量 | Pearson $r$ | $p$ 值 | 来源 |
|---|---|---:|---:|---:|---|
| EEGBCI Rest (T0) M1 Mu | MI Source M1 Lat_mu | 109 | -0.5460 | 8.245e-10 | `phase2_2_source_eegbci.csv` |
| EEGBCI Rest (T0) M1 1/f Exp | ME Source M1 Lat_exp | 109 | +0.0767 | 4.279e-01 | `phase2_2_source_eegbci.csv` |
| EEGBCI d(MI-ME) S1-M1 Mu dwPLI | MI Source M1 Lat_mu | 109 | -0.3385 | 3.174e-04 | `phase3 + phase2_2` |
| EEGBCI d(MI-ME) SMA-M1 Beta dwPLI | MI Source M1 Lat_mu | 109 | -0.2587 | 6.610e-03 | `phase3 + phase2_2` |
| Chang2025 MI S1-M1 Mu dwPLI | MI Source M1 Lat_mu | 28 | -0.3372 | 7.933e-02 | `phase2_2_source_chang2025.csv` |
| EEGBCI ME S1 Lat_exp | ME M1 Lat_exp | 109 | +0.4547 | 6.802e-07 | `phase2_2_source_eegbci.csv` |
| Chang2025 Aux S1 Lat_exp | Aux M1 Lat_exp | 28 | +0.5604 | 1.925e-03 | `phase2_2_source_chang2025.csv` |

## 5. Phase 5：计算特异性控制（CTF 泄漏矩阵、Specparam 仿真与 ERP 剥离 / 正交化）

| 控制检验项 | 样本量 / 设定 | 关键指标数值 / 对比 | $t$ 值 | $p_t$ | $p_w$ | 来源 |
|---|---|---|---:|---:|---:|---|
| CTF & Sim (EEGBCI_64ch / Pure_M1_Steepening) | Montage | M1->S1=0.945, S1->M1=0.797, M1->Occ=0.016; Sim S1/M1=0.736 | - | - | - | `phase5_ctf_summary.csv` |
| CTF & Sim (EEGBCI_64ch / Pure_S1_Steepening) | Montage | M1->S1=0.945, S1->M1=0.797, M1->Occ=0.016; Sim S1/M1=1.290 | - | - | - | `phase5_ctf_summary.csv` |
| CTF & Sim (Chang2025_59ch / Pure_M1_Steepening) | Montage | M1->S1=0.951, S1->M1=0.797, M1->Occ=0.024; Sim S1/M1=0.684 | - | - | - | `phase5_ctf_summary.csv` |
| CTF & Sim (Chang2025_59ch / Pure_S1_Steepening) | Montage | M1->S1=0.951, S1->M1=0.797, M1->Occ=0.024; Sim S1/M1=1.362 | - | - | - | `phase5_ctf_summary.csv` |
| Specparam Sim (FullEpoch_3.3s, true=0.75, Null_Pure1f) | n_mc=100 | resid_mu=+0.015, est=0.7576±0.0264, bias=+0.0076 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=0.75, Strong_ERD_ME) | n_mc=100 | resid_mu=+0.043, est=0.7481±0.0244, bias=-0.0019 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=0.75, Moderate_Mu_MI) | n_mc=100 | resid_mu=+0.298, est=0.7281±0.0181, bias=-0.0219 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=0.75, High_Idling_Rest) | n_mc=100 | resid_mu=+0.526, est=0.7080±0.0218, bias=-0.0420 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=1.00, Null_Pure1f) | n_mc=100 | resid_mu=+0.015, est=1.0117±0.0257, bias=+0.0117 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=1.00, Strong_ERD_ME) | n_mc=100 | resid_mu=+0.044, est=1.0022±0.0213, bias=+0.0022 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=1.00, Moderate_Mu_MI) | n_mc=100 | resid_mu=+0.300, est=0.9786±0.0172, bias=-0.0214 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (FullEpoch_3.3s, true=1.00, High_Idling_Rest) | n_mc=100 | resid_mu=+0.528, est=0.9605±0.0195, bias=-0.0395 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=0.75, Null_Pure1f) | n_mc=100 | resid_mu=+0.003, est=0.7649±0.0218, bias=+0.0149 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=0.75, Strong_ERD_ME) | n_mc=100 | resid_mu=+0.035, est=0.7578±0.0207, bias=+0.0078 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=0.75, Moderate_Mu_MI) | n_mc=100 | resid_mu=+0.295, est=0.7384±0.0180, bias=-0.0116 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=0.75, High_Idling_Rest) | n_mc=100 | resid_mu=+0.521, est=0.7161±0.0180, bias=-0.0339 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=1.00, Null_Pure1f) | n_mc=100 | resid_mu=+0.003, est=1.0200±0.0241, bias=+0.0200 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=1.00, Strong_ERD_ME) | n_mc=100 | resid_mu=+0.036, est=1.0109±0.0221, bias=+0.0109 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=1.00, Moderate_Mu_MI) | n_mc=100 | resid_mu=+0.291, est=0.9912±0.0180, bias=-0.0088 | - | - | - | `phase5_specparam_sim.csv` |
| Specparam Sim (LateWindow_2.3s, true=1.00, High_Idling_Rest) | n_mc=100 | resid_mu=+0.520, est=0.9727±0.0203, bias=-0.0273 | - | - | - | `phase5_specparam_sim.csv` |
| Combined ME ERPsub S1 1/f (Ipsi vs Contra) | 137 | +0.8444 -> +0.9493 (diff=+0.1049) | +10.710 | 8.678e-20 | 2.883e-17 | `phase5_erpsub_*.csv` |
| Combined ME ERPsub M1 1/f (Ipsi vs Contra) | 137 | +0.8969 -> +0.9598 (diff=+0.0630) | +4.832 | 3.601e-06 | 3.177e-08 | `phase5_erpsub_*.csv` |
| Combined ERPsub S1 Lat_exp (MI vs ME) | 137 | +0.0411 -> +0.1049 (diff=+0.0637) | +3.925 | 1.372e-04 | 5.587e-07 | `phase5_erpsub_*.csv` |
| Combined ERPsub M1 Lat_exp (MI vs ME) | 137 | +0.0297 -> +0.0630 (diff=+0.0332) | +1.686 | 9.414e-02 | 9.596e-03 | `phase5_erpsub_*.csv` |
| Combined ERPsub M1 Lat_mu (ME vs MI) | 137 | -0.0234 -> -0.0394 (diff=-0.0160) | -2.248 | 2.618e-02 | 4.008e-02 | `phase5_erpsub_*.csv` |
| Combined ERPsub SMA Lat_mu (ME vs MI) | 137 | -0.0083 -> -0.0227 (diff=-0.0143) | -2.715 | 7.492e-03 | 1.891e-02 | `phase5_erpsub_*.csv` |
| Combined ME Orth(S1\|M1) S1 1/f (Ipsi vs Contra) | 137 | +0.9488 -> +1.0106 (diff=+0.0619) | +5.573 | 1.295e-07 | 2.169e-08 | `phase5_erpsub_*.csv` |
| Combined Orth(S1\|M1) S1 Lat_exp (MI vs ME) | 137 | +0.0174 -> +0.0619 (diff=+0.0445) | +2.836 | 5.259e-03 | 1.191e-03 | `phase5_erpsub_*.csv` |
| Combined ME Orth(M1\|S1) M1 1/f (Ipsi vs Contra) | 137 | +0.9829 -> +1.0172 (diff=+0.0343) | +2.700 | 7.804e-03 | 5.709e-03 | `phase5_erpsub_*.csv` |
| Chang2025 Aux ERPsub S1 1/f (Ipsi vs Contra) | 28 | +0.8253 -> +0.8751 (diff=+0.0499) | +1.969 | 5.928e-02 | 3.368e-02 | `phase5_erpsub_chang2025.csv` |
| Chang2025 Aux ERPsub M1 mu (Ipsi vs Contra) | 28 | +0.0733 -> +0.0407 (diff=-0.0326) | -2.866 | 7.950e-03 | 1.184e-02 | `phase5_erpsub_chang2025.csv` |
| Chang2025 Aux Orth(S1\|M1) S1 1/f (Ipsi vs Contra) | 28 | +0.8297 -> +0.9045 (diff=+0.0748) | +1.775 | 8.717e-02 | 6.624e-02 | `phase5_erpsub_chang2025.csv` |
