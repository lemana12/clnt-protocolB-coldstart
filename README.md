# Protocol B (K-shot simulated cold start) for graph contrastive recommenders

Code, split metadata and analysis scripts for the manuscript
*Simulated Cold-Start Evaluation for Graph Contrastive Recommenders*.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25603770.svg)](https://doi.org/10.5281/zenodo.25603770)

Version 1.0.0 is archived in Zenodo at <https://doi.org/10.5281/zenodo.25603770>.
To cite every version, use <https://doi.org/10.5281/zenodo.25603769>.

The paper specifies **Protocol B with K=5**, a simulated cold-start protocol for public k-core
dumps. It uses the protocol in a LightGCN-family case study on Gowalla (three seeds), with transfer
checks on Amazon-Book and Yelp2018.

Please read these limits before you reuse the code.

- Protocol B is a **simulated** cold start. Designated cold entities keep up to K training edges. It is
  not zero-shot cold start with side information. All models here are ID-only.
- GCLNT++ and GCLNT-X boost the noise of a "cold mask". With `cold_mask=designated` the mask is the
  protocol's cold label, which a deployed system does not have. With `cold_mask=degree` the mask is
  every user and item with at most 5 training edges, and it needs no label. The paper reports both.
- SimGCL has the best overall Recall@20 and NDCG@20 on Gowalla. No GCLNT-X variant beats it overall.
- The paired tests cover user sampling only. They do not include seed variance.

## Layout

| Path | Content |
|---|---|
| `src/` | Data processing and Protocol B construction, models (LightGCN, SGL, SimGCL, GCLNT, GCLNT++, GCLNT-X), trainer, evaluator |
| `configs/` | One YAML file per method, with shared defaults in `default.yaml` |
| `scripts/` | `prepare_data.py` (builds the splits), `train.py` (one run), `test_metrics.py`, `collect_results.py`, `audit_coldstart.py`, `summarize_gclntx_multiseed.py`, `smoke_eval.py` |
| `analysis/` | Per-user re-ranking, MostPop and ItemKNN baselines, paired bootstrap and permutation tests, natural-sparse partition, figure data, and their stored outputs (`*.csv`, `*.json`) |
| `splits/` | Protocol metadata (`meta.json`) and the designated cold user and item ids for all three datasets and K = 1, 3, 5, plus `SHA256SUMS.txt` for every split file |
| `results/` | Seed-42 K-sensitivity table and the epoch-budget table |

## Setup

```bash
python -m venv .venv
# PyTorch 1.13.1 was used. Install the build that matches your CUDA driver first, then:
pip install -r requirements.txt
```

The reported runs used one RTX 3070 Laptop GPU (8 GB), Python 3.10 and PyTorch 1.13.1+cu116.
Training is not bit-wise deterministic on GPU. Expect small differences from the reported means.

## Data

The raw dumps are not in this repository. Download the LightGCN versions of Gowalla, Yelp2018 and
Amazon-Book from <https://github.com/kuandeng/LightGCN/tree/master/Data> and place them as
`data/raw/<dataset>/{train.txt,test.txt,user_list.txt,item_list.txt}` with the dataset names
`gowalla`, `yelp2018` and `amazon-book`. Check the license terms of each dataset before you reuse it.

## Build the splits

```bash
python scripts/prepare_data.py
```

This writes `data/processed/<dataset>/protocol_B/K{1,3,5}/`. The split seed is 2020. Designated cold
entities are 20% of the users and items with training degree at least max(10, K+5). The sampling
seeds are s+17K for the entities and s+101K for the edge drop.

Compare your files with the published checksums to confirm that you rebuilt the same splits:

```bash
cd data/processed
sha256sum -c ../../splits/SHA256SUMS.txt
```

`splits/` also holds `new_users.npy`, `new_items.npy` and `meta.json` for each split, so you can
check the cold sets and the partition sizes without any raw data.

## Train and evaluate one run

```bash
python scripts/train.py --config configs/simgcl.yaml --dataset gowalla --seed 42 --K 5 \
    --run-name simgcl_gowalla_B5_seed42
```

Each run writes its config, log, `result.json` (all partitions, top-10/20/50) and the best
checkpoint to `results/checkpoints/<run-name>/`. Override any config key with `--set key=value`.

Examples that match the run names that `analysis/` expects (seeds 42, 123, 456):

```bash
# SimGCL, LightGCN
python scripts/train.py --config configs/simgcl.yaml   --dataset gowalla --seed 42 --K 5 --run-name simgcl_gowalla_B5_seed42
python scripts/train.py --config configs/lightgcn.yaml --dataset gowalla --seed 42 --K 5 --run-name lightgcn_gowalla_B5_seed42

# GCLNT++ with the designated mask, and with the label-free degree mask
python scripts/train.py --config configs/gclntpp.yaml --dataset gowalla --seed 42 --K 5 --run-name gclntpp_gowalla_B5_seed42
python scripts/train.py --config configs/gclntpp.yaml --dataset gowalla --seed 42 --K 5 --run-name gclntpp_degmask_gowalla_B5_seed42 \
    --set gclntpp.cold_mask=degree --set gclntpp.cold_degree_threshold=5

# T1 (boost control, no item-item fusion) and T2+T3 (item-item fusion) at b=1.0
python scripts/train.py --config configs/gclntx.yaml      --dataset gowalla --seed 42 --K 5 --run-name gclntx_t1_b10_l10_gowalla_B5_seed42 \
    --set gclntpp.cold_noise_boost=1.0 --set gclnt.lambda_cl=0.1 --set gclntx.anneal_cold_noise=false --set gclntx.use_ii=false
python scripts/train.py --config configs/gclntx_t2t3.yaml --dataset gowalla --seed 42 --K 5 --run-name gclntx_t2t3_b10_l10_gowalla_B5_seed42 \
    --set gclntpp.cold_noise_boost=1.0 --set gclnt.lambda_cl=0.1 --set gclntx.anneal_cold_noise=false --set gclntx.use_ii=true --set gclntx.ii_beta=0.3
```

For T2+T3 with b=1.5, set `gclntpp.cold_noise_boost=1.5`. Add the two `cold_mask` overrides above
for the degree-mask version. The K-sensitivity runs use `--K 1` and `--K 3`.

## Analysis

All scripts in `analysis/` use paths relative to the repository. Run them from the repository root.

```bash
python analysis/per_user_rankings.py      # re-ranks each finished run, must reproduce result.json to 1e-6
python analysis/baselines_nongraph.py     # MostPop and ItemKNN (selects k on validation NDCG@20)
python analysis/paired_stats.py           # paired bootstrap (95% CI) and sign-flip permutation tests, Holm over all tests
python analysis/partition_table.py        # partition table, including the natural-sparse partition (NS)
python analysis/manuscript_numbers.py     # mean and sample SD over seeds
python analysis/plot_pareto.py            # overall versus P2 plot
```

The CSV and JSON files in `analysis/` are the outputs that the manuscript tables use.

## What is not included

- Raw and processed datasets (see "Data").
- Model checkpoints and per-user ranking files. They are large. Training the runs again takes
  several GPU hours per run on the hardware above.
- Logs and the TensorBoard files.

## License

The code is released under the MIT license (see `LICENSE`). The datasets keep their own licenses.
