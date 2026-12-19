# FedZT-Edge

**Federated intrusion detection for resource-constrained edge networks**

Can an edge network coordinate intrusion detection while keeping training records local? FedZT-Edge explores that question with federated learning, a client update filter and an adaptive trust policy. The study compares seven configurations on two traffic samples.

[Implementation](Phase%203/src/) · [Tests](Phase%203/tests/) · [Experiment tables](Phase%203/results/tables/) · [Research paper](Phase%204/24i-0069_24i-0074_Cnet_Phase_4.pdf) · [Poster](Phase%205/24i0069_24i0074_poster_FINAL.pdf)

## What the experiments show

The centralized classifier achieved the highest mean F1 on both samples. In the non-IID setting, the complete pipeline gave up 0.92 percentage points of F1 on UNSW-NB15 and 2.18 points on CICIDS2017 compared with standard FedAvg. The tables let readers examine the extra policy and filtering stages alongside that cost.

| Configuration | UNSW-NB15 F1 | CICIDS2017 F1 |
| --- | ---: | ---: |
| Pooled training | 0.8784 | 0.9690 |
| Non-IID FedAvg | 0.8499 | 0.9371 |
| Non-IID FedProx | 0.8407 | 0.9165 |
| **FedZT-Edge** | **0.8407** | **0.9153** |
| Isolated local model | 0.4971 | 0.5608 |

The [UNSW-NB15](Phase%203/results/tables/baselines_summary_unsw_nb15.csv) and [CICIDS2017](Phase%203/results/tables/baselines_summary_cicids2017.csv) summaries average three seeds. The [data manifest](Phase%203/data/data_manifest.json) describes 30,000 and 26,232 records respectively. The CICIDS2017 slice covers benign and DDoS traffic only. Results apply to these samples.

## System design

```mermaid
flowchart LR
    A[Local traffic features] --> B[Simulated Wasm inference]
    B --> C[Local classification]
    A --> D[Client training]
    D --> E[Update filter]
    E --> F[Federated aggregation]
    F --> D
    C --> G[Trust policy]
    G --> H[Policy decision]
```

The [implementation guide](Phase%203/README.md) describes preprocessing, the federated models, policy logic, protected messages and resource accounting. Wasm execution uses a Python overhead model. Energy values are estimates. The simulation does not establish performance on physical edge hardware.

## Check the published numbers

The first check needs only Python. It reads 42 saved runs, checks the seeds and compares the F1 and accuracy means with both summary tables.

```sh
cd "Phase 3"
python check_results.py
```

To run the implementation tests in a fresh Python environment, stay in `Phase 3` and run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Rebuild baseline results

Use a separate working copy to avoid overwriting saved output. From `Phase 3` run each step in order.

```sh
python data/download_and_prepare_datasets.py
python -m src.preprocessing
python experiments/run_baselines.py
```

**Check the acquisition log before training.** The downloader can generate synthetic fallback data if a source is unavailable. Keep those runs separate and compare the downloaded files against the saved manifest before interpreting the scores. Raw traffic and serialized training matrices stay local.

The [experiment directory](Phase%203/experiments/) contains the individual studies. [Phase 4](Phase%204/) holds the manuscript and figures, and [Phase 5](Phase%205/) contains the final presentation materials.
