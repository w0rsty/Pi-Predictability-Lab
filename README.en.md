# Pi-Predictability-Lab

[![CI](https://github.com/w0rsty/Pi-Predictability-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/w0rsty/Pi-Predictability-Lab/actions/workflows/ci.yml)
[![Pages](https://img.shields.io/badge/Live_Lab-GitHub_Pages-BF4328)](https://w0rsty.github.io/Pi-Predictability-Lab/)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![README Русский](https://img.shields.io/badge/README-Русский-235A63)](README.md)

**Language / Язык:** [Русский](README.md) · **English**

> **Interactive Web Laboratory:** [w0rsty.github.io/Pi-Predictability-Lab](https://w0rsty.github.io/Pi-Predictability-Lab/) — browser-based `DigitTransformer` ONNX models, 2D Random Walk, $\pi$ Piano Synth, Human vs. Neural Arena, Backdoor Designer, Dream Lab, Transformer X-Ray (`Logit Lens`, $Q \times K$ attention matrices, 3D PCA trajectories), 9-act Guided Tour, and 48-term Scientific Glossary.

Whether the digit expansion of $\pi$ is indistinguishable from uniform random noise remains one of the oldest open questions in number theory (the normality conjecture). In machine learning, claims of "predicting" the next digits of $\pi$ appear periodically, yet careful inspection almost always traces them back to sliding-window overlap between train and test splits or memorization of a short prefix.

**Pi-Predictability-Lab** probes the limits of autoregressive next-digit prediction across irrational constants with unproved normality ($\pi, e, \sqrt{2}$), across bases (`Base-2 / 10 / 16`), and across PRNG streams on sequences of up to $10^6$ symbols under a strict chronological `80 / 10 / 10` split. To separate true information-theoretic ceilings from pipeline bugs, four parameter-matched neural architectures (`DigitMLP`, `DigitCNN`, `DigitGRU`, `DigitTransformer`) and a `PPM-C` suffix compressor are evaluated side-by-side on constants ($H_0$) and algorithmic sequences ($H_1$: periodic fractions, the continued fraction of $e$, Champernowne's constant, and a bijective two-lag backdoor embedded in `os.urandom`).

| Claim | Evidence (Exact Metrics) | Limitation |
| --- | --- | --- |
| Irrational constants ($\pi, e, \sqrt{2}$) and PRNGs are indistinguishable from a uniform code $\log_2 K$ | `9.74–10.16%` in Base-10 (`3.3219–3.3248` bits/symbol vs ceiling `3.3219`), $p_{\text{McNemar}} \in [0.17, 0.97]$ vs `Markov_k3` | On `N=99,936` test windows, `MDE = 0.27 pp` (`80%` power); single `seed=42`; correlations below `0.27 pp` are undetectable |
| Representing $\pi$ in `Base-16` (BBP-motivated) and a 20-bit coordinate oracle $n \to d_n$ yield no autoregressive gain | `Base-16`: `6.22–6.32%` (`4.0000–4.0019` bits, ceiling `4.0`); $n \to d_n$: `6.20–6.26%` (`Base-16`), `9.85–10.00%` (`Base-10`), $p \ge 0.205$; on positive control `coord_ctrl_hex`, `DigitMLP` reaches `100.00%` ($Z=+1224.7\sigma$) | Digits were generated via `mpmath` rather than modular BBP extraction; on `coord_ctrl_mod10` ($n \bmod 10$) models learn the parity bit (`20.00%`) without resolving global mod-5 sums |
| On algorithmic sequences (`e_cf`, `champernowne`), neural nets beat `PPM_o8` suffix memory and periodic tests | `e_cf`: `DigitTransformer` `99.996%` (`0.00024` bits) vs `PPM_o8` `57.71%`; `champernowne`: `DigitMLP` `99.998%` vs `PPM_o8` `19.99%` | In `champernowne`, positions after `488,889` consist solely of 6-digit integers `100000..185184` — models learned step-6 counting rather than arbitrary digit length |
| Scaling window (`L=32..128`) and parameters (`50K..1.5M`) fails on $\pi$, while disabling regularization leads to Train memorization | `true_pi`: `9.73–10.14%`, $\|Z\| \le 2.84\sigma$; on `10K` digits for `200` epochs, a `1.54M` model hits `99.03%` Train (`99.27%` @ ep 160) and `27.402` bits on Test | `patience=1` in the $H_0$ `L={32,64,128}` block; `1/97` solves at `L=32` because all 96 2-grams are unique ($10^2 > 97$) |
| `DigitTransformer` uncovers a two-lag backdoor in `os.urandom` invisible to $\chi^2$, KS, ACF, and `PPM_o8` | Overall `13.83%` (`Z = +40.36σ`), Targeted (`mask==1`) `100.00%` (`4,119/4,119`, `Z = +192.54σ`); classical $\chi^2\ p=0.957$, `PPM_o8` `9.93%` | Trigger density `4.066%` (cascade shifts `~+3.4σ` from `4.000%`); `BigCrush`/`PractRand`, `MLP`, `CNN`, and exhaustive lag-pair search were not run |
| Head ablation and linear probing isolate specialized circuits and recurrent memory without false positives on $\pi$ | Holm–Bonferroni over `120` tests: `33/120` significant, `true_pi` `0/12`; `L0-H2` on `e_cf` drops `-1.93 pp` on `2k`, `L0-H1` on `backdoor` drops `-13.11 pp` | `e_cf_phase` and `rat97_phase` are already `100%` linearly separable without training; `DigitGRU` (`H=160`) and `DigitTransformer` (`d=96`) differ in hidden size |

![Normalized bitrate heatmap across 9 sequences](results/04_exp2_constants/exp2_heatmap_bits.png)

## Main Benchmark Across 9 Sequences (`L = 64`)

Full metrics are stored in [`results/04_exp2_constants/metrics.csv`](results/04_exp2_constants/metrics.csv), and paired McNemar tests in [`results/04_exp2_constants/stat_audit.json`](results/04_exp2_constants/stat_audit.json). All models were trained under a strict chronological `80 / 10 / 10` split (`N = 1,000,000`; `250,000` tokens for `pi_cf`), `seed = 42`.

| Dataset ($K$, group) | Ceiling $\log_2 K$ | `PPM_o8` Acc / Bits | `LightGBM` Acc / Bits | Best Neural Model (Acc / Bits) |
| --- | :---: | :---: | :---: | --- |
| `true_pi` (10, $H_0$) | `3.3219` | `9.89%` / `3.7740` | `10.08%` / `3.3220` | `DigitTransformer`: `9.99%` / `3.3246` |
| `e` (10, $H_0$) | `3.3219` | `9.93%` / `3.7737` | `10.17%` / `3.3220` | `DigitGRU`: `10.06%` / `3.3222` |
| `sqrt2` (10, $H_0$) | `3.3219` | `10.00%` / `3.7650` | `9.85%` / `3.3221` | `DigitCNN`: `10.16%` / `3.3220` |
| `mt19937` (10, $H_0$) | `3.3219` | `9.93%` / `3.7738` | `9.94%` / `3.3221` | `DigitCNN`: `10.09%` / `3.3219` |
| `csprng` (10, $H_0$) | `3.3219` | `10.06%` / `3.7714` | `10.04%` / `3.3221` | `DigitTransformer`: `10.09%` / `3.3245` |
| `pi_cf` (11, $H_0^*$) | `3.4594` | `66.44%` / `1.7977` | `69.31%` / `1.6061` | All 4: `69.32%` / `1.5975–1.5992` |
| `rational_1_999983` (10, $H_1$) | `3.3219` | `43.84%` / `2.4863` | `98.99%` / `0.1847` | `DigitGRU`: `99.974%` / `0.00155` |
| `champernowne` (10, $H_1$) | `3.3219` | `19.99%` / `3.6368` | `65.21%` / `1.8290` | `DigitMLP`: `99.998%` / `0.00027` |
| `e_cf` (11, $H_1$) | `3.4594` | `57.71%` / `2.3119` | `48.77%` / `2.7606` | `DigitTransformer`: `99.996%` / `0.00024` |

## Project Layout (`01..07`) and Architectures

```text
├── configs/config.yaml   # Data config, 80/10/10 split ratios, and training defaults
├── docs/RESEARCH_LOG.md  # Chronological research logbook (hypotheses, fixes, metrics)
├── experiments/          # Experiment scripts 01..07
├── notebooks/            # Exploratory sanity checks & data-leakage demonstrations
├── results/              # Curated CSV/JSON summaries and PNG figures (01..07)
├── src/                  # Data generators, Dataset, baselines, models, trainer, viz/
└── tests/                # CPU tests for causality, zero-leakage, stats, and PPM-C
```

Fair architectural comparisons are budgeted at `~250K` trainable parameters with dimensions aligned to multiples of 8 for Tensor Cores (`RTX 3060 Ti`):

| Model | Architecture ([`src/models.py`](src/models.py)) | Params (`K=10, L=64`) |
| --- | --- | :---: |
| `DigitMLP` | Embedding `d=16`, flattened `L*16`, three `Linear + LayerNorm + GELU` blocks | `247,650` |
| `DigitCNN` | Dilated `1D-CNN`, 4 residual blocks `(1, 2, 8, 16)` (`BatchNorm1d` in Exp 1–3; `LayerNorm` default post-Exp 4) | `249,658` |
| `DigitGRU` | 2-layer `GRU` (`H=160` for `cuDNN`) + `FP32` output projection | `242,090` |
| `DigitTransformer` | Pre-LN GPT decoder (`3` layers, `4` heads, `d_model=96`), causal `SDPA`, Weight Tying (`learned` / optional `RoPE`) | `250,080` |

## Experiment Breakdown (`01..07`)

### 01–03. Classical Statistics, Baselines, and Pipeline Sanity Check (`hacked_pi`)

In [`results/01_classical_stats/metrics.csv`](results/01_classical_stats/metrics.csv) on `1,000,000` digits, $\pi, e, \sqrt{2}$, and both PRNGs pass the $\chi^2$ uniformity test ($p \in [0.054, 0.940]$) and the blocked Kolmogorov–Smirnov test ($p \in [0.243, 0.924]$). In [`results/02_baselines/metrics.csv`](results/02_baselines/metrics.csv) and [`results/03_exp1_sanity/ppm_vs_neural_comparison.csv`](results/03_exp1_sanity/ppm_vs_neural_comparison.csv), three synthetic modifications of $\pi$ confirm pipeline sensitivity: `DigitGRU` leads on periodic `Tier 1` (`period 50`, `Targeted CE = 0.0357`), `DigitCNN` dominates modular arithmetic `Tier 2` (`0.000013`), and on noisy `Tier 3` (`p = 0.5`) `DigitCNN` converges to the Bayes-optimal confidence (`55.28%` vs theoretical `55.0%`).

![Architecture comparison in Experiment 1](results/03_exp1_sanity/exp1_arch_battle_mlp_cnn_gru_transformer.png)

### 05. Radices `Base-2 / 10 / 16`

Motivated by the Bailey–Borwein–Plouffe formula (BBP, 1997), we tested whether hexadecimal digits of $\pi$ expose local structure to autoregressive models. Sequences `pi_base2` (`1M` bits), `true_pi`, and `pi_base16` (`1M` nibbles, bit-exact against `pi_base2` with zero mismatches) were generated via `mpmath` ([`results/05_exp3_bases/metrics.csv`](results/05_exp3_bases/metrics.csv)). Both 4-bit blocks in `Base-2` and single nibbles in `Base-16` hit the same `4.0000`-bit ceiling (`4.0000–4.0019` bits), and paired McNemar tests vs. `Uniform` show no significant shift in any base (`min raw p = 0.0584` for `PPM_o8` on `Base-16`; neural models $p \in [0.085, 1.000]$).

<details>
<summary>Table: Normalized bitrate (bits / log2 K) and McNemar tests across three radices</summary>

| Radix ($K$) | Ceiling (bits) | `PPM_o8` (norm.) | `DigitMLP` | `DigitCNN` | `DigitGRU` | `DigitTransformer` | McNemar vs `Uniform` (Transformer / min across models) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `Base-2` (2) | `1.0000` | `1.00022` | `0.99999` (`50.14%`) | `1.00004` (`50.01%`) | `1.00002` (`50.01%`) | `1.00034` (`50.01%`) | `1.000` / `0.461` |
| `Base-10` (10) | `3.3219` | `1.13607` | `1.00023` (`9.74%`) | `1.00011` (`9.96%`) | `1.00003` (`9.80%`) | `1.00082` (`9.99%`) | `0.768` / `0.085` |
| `Base-16` (16) | `4.0000` | `1.12019` | `1.00016` (`6.22%`) | `1.00001` (`6.25%`) | `1.00005` (`6.32%`) | `1.00047` (`6.25%`) | `0.407` / `0.058` |

</details>

### 06. Scaling (`L = 32..128`, `50K–1.5M`) and Memorization Stress-Test

Increasing window length and parameter count from `~50K` to `~1.54M` ([`results/06_exp4_scaling/metrics.csv`](results/06_exp4_scaling/metrics.csv)) yields no improvement on `true_pi` (`9.73–10.14%`, $|Z| \le 2.84\sigma$). On `champernowne`, scaling `DigitTransformer` cuts bit error by `30×` (`0.01020 -> 0.000335` bits, `99.995%`), whereas `BatchNorm1d`-based `DigitCNN` degraded (`99.52% -> 98.95%`); an isolated control run with channel-wise `LayerNorm` at exact parameter parity ([`cnn_norm_isolation.csv`](results/06_exp4_scaling/cnn_norm_isolation.csv)) removes the degradation completely (`99.38% -> 99.73% -> 99.85%`, heavy bitrate dropping from `0.0798` to `0.0109` bits). On `10,000` digits of $\pi$ without `dropout` or `EarlyStopping`, a `1.54M` model memorizes Train to `99.27%` (`0.0385` bits) by epoch `160` and ends at `99.03%` Train vs. `10.68%` Test (`27.402` bits/symbol cross-entropy, [`memorization_curve.csv`](results/06_exp4_scaling/memorization_curve.csv)).

![Memorization curve on 10K digits of pi without regularization](results/06_exp4_scaling/exp4_memorization_scissors.png)

### 07. Mechanistic Interpretability, PRNG Backdoor Detector, and BBP Oracle

1. **Embedding Geometry ([`embedding_geometry.json`](results/07_exp5_mech_interp/embedding_geometry.json)):** On structured datasets, `DigitTransformer` learns higher cosine similarity between adjacent digits `0..8` than non-adjacent digits, confirmed via one-sided permutation tests (`10,000` resamples): `rational_1_999983` (`+0.1400` vs `-0.0147`, diff `+0.1578`, $p_{\text{perm}} = 0.0001$), `e_cf` (`+0.0842` vs `+0.0140`, `+0.0731`, $p_{\text{perm}} = 0.0298$), and `champernowne` (`+0.0699` vs `-0.0011`, `+0.0733`, $p_{\text{perm}} = 0.0191$). On `true_pi` (`+0.0604` vs `+0.0441`, $p_{\text{perm}} = 0.3055$) and `memorization_10k_heavy` (`+0.0053` vs `+0.0020`, $p_{\text{perm}} = 0.4911$), geometry is indistinguishable from random.
2. **Causal Head Ablation ([`head_ablation.csv`](results/07_exp5_mech_interp/head_ablation.csv)):** Out of `120` paired McNemar tests, `49` pass raw `p < 0.05` and `33` survive global Holm–Bonferroni correction. All `3/12` weak fluctuations on `true_pi` (`min L0-H2 p = 0.0089`) are filtered out (`p_holm = 0.695` and `1.0`, leaving `0/12` heads on `true_pi`). On `e_cf`, head `L0-H2` specifically drives even `2k` terms (`-1.93 pp`, $p_{\text{holm}} = 1.96 \cdot 10^{-314}$) with zero effect on `1, ;` (`0.00 pp`, $p_{\text{holm}} = 1.0$), while on `champernowne` responsibility concentrates in `L0-H3` (`-1.58 pp` overall, $p_{\text{holm}} < 10^{-300}$) and `L0-H2` (`-2.92 pp` on `inc_digit`).
3. **Linear Probing ([`linear_probing.csv`](results/07_exp5_mech_interp/linear_probing.csv)):** An `8,000 / 1,936` split (`1,872` for `rat97_phase`) with a clean `+ window_size` gap shows `e_cf_phase` and `rat97_phase` are already `100.0%` linearly separable on untrained projections. On `champernowne`, trained `DigitGRU` (`H = 160`) encodes digit position (`86.93%` vs `65.13%` for `DigitTransformer` `d_model = 96`, $p_{\text{McNemar}} \le 2.11 \cdot 10^{-77}$ over `Untrained`) and carry boundaries `champ_carry` (`Balanced Acc = 98.44%`, `F1_pos = 0.9841`, `PR-AUC = 0.9982`, $p = 2.84 \cdot 10^{-10}$), whereas `DigitTransformer` shows no significant gain over its untrained baseline on carry (`Balanced Acc = 70.29%`, `PR-AUC = 0.8013`, $p = 0.541$).
4. **CSPRNG Backdoor Detection ([`results/07_exp5_mech_interp/metrics.csv`](results/07_exp5_mech_interp/metrics.csv)):** A bijective rule over lags `t-24, t-7` (`4.066%` trigger density) evades standard tests ($\chi^2\ p = 0.9566$, `KS` $p = 0.1974$, $\max|\text{ACF}| = 0.00269 < 0.00336$ Bonferroni threshold, `lzma` `3.501` bits) and `PPM_o8` (`9.92%` overall, `9.93%` targeted). `DigitGRU` reaches `43.17%` on triggers (`1,778 / 4,119`, `Overall Acc = 11.41%`, `Overall Z = +14.86σ`, `Targeted Z = +70.95σ`), while `DigitTransformer` achieves `Overall Acc = 13.83%` (`13,821 / 99,936`, `Overall Z = +40.36σ`, `CE = 2.2080`) and `100.00%` (`4,119 / 4,119`, `Targeted Z = +192.54σ`, `Targeted CE = 0.000014`) at `mask == 1`. Head `L0-H1` places `69.43%` attention mass on `t-24` and `30.56%` on `t-7`; causal ablation ([`head_ablation_backdoor.csv`](results/07_exp5_mech_interp/head_ablation_backdoor.csv)) drops trigger accuracy by `-13.11 pp` (`100.00% -> 86.89%`, $p_{\text{holm}} = 1.33 \cdot 10^{-161}$), with `L0-H2` adding `-3.86 pp` ($p_{\text{holm}} = 6.29 \cdot 10^{-47}$).
5. **Coordinate Oracle ($n \to d_n$):** Predicting digits directly from 20-bit binary index $n$ stays at chance on both `pi_base16` (`DigitMLP` `6.26%`, $p = 0.441$; `DigitTransformer` `6.20%`, $p = 0.205$) and `true_pi` (`10.00%`, $p = 0.824$; `9.85%`, $p = 0.414$). Positive controls verify the exact 20-bit architectures train cleanly: on `coord_ctrl_hex` (`(n ^ (n >> 4) ^ (n >> 8)) & 15`, `radix=16`), `DigitMLP` reaches `100.000%` (`100,000/100,000`, `0.000102` bits, $Z = +1224.74\sigma$) and `DigitTransformer` hits `25.003%` (`2.001` bits, $Z = +244.99\sigma$, $p < 10^{-300}$); on `coord_ctrl_mod10` ($n \bmod 10$), both models reach `20.000%` (`2.322` bits $= \log_2 5$, $Z = +105.41\sigma$), solving the parity bit cleanly.

![CSPRNG crypto-backdoor detector and lag attention profile](results/07_exp5_mech_interp/exp5_crypto_backdoor_xray.png)

## Limitations

1. **Statistical Power & Single Seed:** Across `N = 99,936` Base-10 test windows, standard error is `SE = 0.095 pp` and Minimum Detectable Effect at `80%` power (`alpha = 0.05`) is `MDE = 0.27 pp`. All primary runs use `seed = 42` without multi-seed averaging, and baseline `true_pi` runs were shared across Experiments 1–3.
2. **Champernowne Structure & `BatchNorm1d` Drift:** Natural integers up to `99,999` occupy `488,889` digits, so Val and Test contain exclusively 6-digit integers (`100000..185184`; `LightGBM`, trained on a `200K` prefix of 1–5-digit numbers, got `65.21%` due to this shift). The isolated control in [`cnn_norm_isolation.csv`](results/06_exp4_scaling/cnn_norm_isolation.csv) proved that `DigitCNN` degradation (`99.52% -> 98.95%`) was caused by `BatchNorm1d` running-stat drift; channel-wise `LayerNorm` restores monotonic scaling (`99.38% -> 99.85%`).
3. **Accelerated Regimes & Coordinate Complexity:** Exp 4 Block A used `patience = 1`. In the 10-epoch 20-bit oracle, `coord_ctrl_mod10` (where `n mod 5` depends on all 20 bits jointly) stops at the parity bit (`20.00%`), whereas bitwise XOR rules (`coord_ctrl_hex`) reach `100.00%`.
4. **Non-i.i.d. Sliding Windows & Probing Dimensions:** Structured datasets (`e_cf`, `rational_1_97`, probing) have strongly correlated consecutive windows; true degrees of freedom scale with periods rather than window counts. In `linear_probing.csv`, Train and Test are separated by `window_size`, though `DigitGRU` (`H = 160`) and `DigitTransformer` (`d_model = 96`) differ in hidden width.
5. **Crypto Audit Coverage & Determinism:** Sequential rewriting in `csprng_backdoor` nudged trigger density to `4.066%` (`40,660 / 10^6`, `~+3.4σ` above `4.00%`). Classical batteries like `TestU01 BigCrush` / `PractRand`, exhaustive lag-pair sweeps, and `MLP`/`DigitCNN`/`LightGBM` backdoor runs were outside scope. Historical Exp 2 tables predate the added `MarkovK0Baseline` in [`src/baselines.py`](src/baselines.py), and early `csprng` cache was generated via `os.urandom` (current [`src/data_generator.py`](src/data_generator.py) supports deterministic `SHAKE-256` and `SHA-256` cache integrity verification).

## Related Work

- Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). *Understanding deep learning requires rethinking generalization* — motivation for the 10K-digit $\pi$ memorization stress-test.
- Olsson, C., Elhage, N., Nanda, N., et al. (2022). *In-context Learning and Induction Heads* — context for per-head causal ablation (`L0-H2`, `L0-H1`).
- Bailey, D. H., Borwein, P. B., & Plouffe, S. (1997). *On the Rapid Computation of Various Polylogarithmic Constants* — BBP digit extraction motivating the `Base-16` and coordinate oracle experiments.
- Cleary, J. G., & Witten, I. H. (1984). *Data Compression Using Adaptive Coding and Partial String Matching* — `PPM-C` suffix-tree baseline.
- L'Ecuyer, P., & Simard, R. (2007). *TestU01: A C Library for Empirical Testing of Random Number Generators* — standard empirical PRNG audit suite beyond this benchmark's classical subset.

## Interactive Web Laboratory

The web application in [`web/`](web/README.md) ships as a self-contained static showcase on GitHub Pages with optional **BYO-Compute** acceleration over a local or tunneled GPU bridge:

- **Overview & Sensory Modes:** Live 2D Random Walk ($\theta_d = 36^\circ \cdot d$) and Web Audio "Pi Piano" synthesizer highlighting injected triggers.
- **Atlas & MechInterp X-Ray:** Interactive Experiment 01–04 charts, embedding PCA geometry, 12-head causal ablation switchboard, and full Transformer X-Ray (`Logit Lens` with untrained baseline, `Grad × Emb` & `Attention Rollout`, causal $Q \times K$ attention matrices, and 3D PCA trajectories).
- **Human vs. AI Arena, Backdoor Sandbox & Dream Lab:** Head-to-head next-digit duel, rational/$p/q$ and `mpmath` formula generator, signal-to-noise trigger threshold slider ($p \in [5\%, 100\%]$), `Browser ONNX` (WASM SIMD) auditing, custom backdoor GPU trainer, and autoregressive dreaming with 2D Random Walk displacement metrics.
- **Guided Tour & Scientific Glossary:** Resizable 9-act presentation tour and 48-term searchable glossary with 3 explanation depth levels and live calculators (`Entropy/PPL`, `Z-score/MDE`, `Holm–Bonferroni`).

## Reproduction & Notebooks

Original GPU runs were executed on Linux (`AMD Ryzen 5 5600X`, `NVIDIA RTX 3060 Ti 8 GB`, `Python 3.14.7`, `PyTorch 2.15.0+cu132`); minimum supported versions (`Python >= 3.11`, `PyTorch >= 2.4`) are declared in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt). Exploratory notebooks are included in [`01_quick_sanity_check.ipynb`](notebooks/01_quick_sanity_check.ipynb) and [`02_leakage_illusion_and_dead_ends.ipynb`](notebooks/02_leakage_illusion_and_dead_ends.ipynb).

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"

./reproduce.sh --quick   # py_compile + CPU pytest + two-sided smoke test (H1 1/97 vs H0 noise)
./reproduce.sh --full    # Full experiment suite 01..07 (CUDA required)
```
