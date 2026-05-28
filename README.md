# Flood Risk Zone Decomposition
### A Decrease and Conquer Framework for Adaptive Flood Risk Zone Decomposition in Indonesian Urban Disaster Management

**Kalyca Nathania Benedicta Manullang, NIM 13524071**  
Makalah IF2211 Strategi Algoritma, Semester II Tahun 2025/2026  
Program Studi Teknik Informatika, STEI, Institut Teknologi Bandung

---

## Overview

This repository contains the complete Python implementation accompanying the paper *"A Decrease and Conquer Framework for Adaptive Flood Risk Zone Decomposition in Indonesian Urban Disaster Management"*.

The framework applies the **variable-size Decrease and Conquer** paradigm to partition urban spatial domains into hierarchically ordered, risk-stratified flood early-warning zones, directly addressing a critical bottleneck in BNPB's disaster response operations.

---

## Algorithm

At each recursion step, the algorithm:

1. **Decreases** the active spatial domain by computing an adaptive pivot threshold:

$$\tau^{(t)} = r_{\min}^{(t)} + \left(r_{\max}^{(t)} - r_{\min}^{(t)}\right) \cdot \frac{\bar{r}^{(t)} - r_{\min}^{(t)}}{r_{\max}^{(t)} - r_{\min}^{(t)}}$$

2. **Partitions** into high-risk retained set and low-risk deferred set (assigned a zone label).

3. **Conquers** by recursing on the retained set until $|U^{(t)}| \leq g$.

The composite flood risk index is:

$$r_i = w_1 \hat{\varphi}_i + w_2 \hat{\delta}_i + w_3 \hat{\kappa}_i + w_4 \hat{\rho}_i$$

---

## Project Structure

```
flood-risk-zone-decomposition/
│
├── main.py                         ← Entry point (run all experiments)
├── requirements.txt
│
├── src/
│   ├── risk_index/
│   │   ├── normalizer.py           ← Min-max normalization 
│   │   └── risk_calculator.py      ← Composite risk index 
│   │
│   ├── algorithm/
│   │   ├── decrease_conquer.py     ← Core D&C algorithm 
│   │   └── baseline_bruteforce.py  ← Uniform-grid baseline
│   │
│   ├── simulation/
│   │   ├── data_generator.py       ← Synthetic Jakarta grid generator
│   │   └── evaluator.py            ← Experiment orchestrator
│   │
│   └── visualization/
│       ├── zone_map.py             ← Zone map & factor heatmaps
│       └── charts.py               ← Runtime & quality charts
│
└── output/
    ├── figures/                    ← Generated PNG figures
    └── results/                    ← Generated CSV result tables
```

---

## Installation

```bash
git clone https://github.com/kalycanbnctaa/flood-risk-zone-decomposition.git
cd flood-risk-zone-decomposition
pip install -r requirements.txt
```

---

## Usage

```bash
# Run all experiments (full 100×100 grid)
python main.py

# Quick demo (30×30 grid, fewer repeats)
python main.py --quick

# Run a specific experiment
python main.py --experiment scalability
python main.py --experiment granularity
python main.py --experiment weights
python main.py --experiment head2head

# Custom granularity and seed
python main.py --granularity 30 --seed 123
```

---

## Experiments

| ID | Name | Description |
|----|------|-------------|
| A  | Scalability | Runtime & memory vs. number of spatial units (100 → 10,000) |
| B  | Granularity sweep | Zone quality metrics vs. granularity parameter g |
| C  | Weight sensitivity | Impact of weight configurations on decomposition |
| D  | Head-to-head | D&C vs. brute-force uniform-grid at matched zone counts |

---

## Output Figures

| File | Description |
|------|-------------|
| `risk_heatmap.png` | Composite risk score heatmap over Jakarta grid |
| `factor_maps.png` | Four normalized geospatial determinant maps |
| `zone_map.png` | Zone assignment with evacuation priority |
| `threshold_trace.png` | Recursion trace: τ^(t) and \|U^(t)\| vs. depth |
| `comparison_map.png` | D&C vs. brute force zone maps side-by-side |
| `runtime_scalability.png` | Runtime comparison across n_units |
| `memory_comparison.png` | Peak memory usage comparison |
| `granularity_sweep.png` | Quality metrics vs. granularity g |
| `quality_comparison.png` | Head-to-head zone quality bar chart |
| `weight_sensitivity.png` | Sensitivity to weight configuration |

---

## License

MIT License. See `LICENSE` for details.
