# NexusFL: Real-Time Attack-Defense Testbed for Federated Learning
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A modular testbed that **attacks** a federated learning (FL) system, **defends** it, and shows what happened round by round on a live dashboard. Built with [Flower](https://flower.ai), PyTorch and Streamlit.

> 7th-semester minor project, B.Tech CSE (AI), Chhattisgarh Swami Vivekanand Technical University (CSVTU), Bhilai. Guide: Mr. Siddharth Meshram.

## Why this project

Federated learning lets hospitals or banks train one shared model without sharing raw data. But the server cannot see the data, so it must trust every client. FedAvg (plain averaging) has no protection: one malicious client can drop accuracy from **88.5% to 10.0% in a single round**. NexusFL measures which defenses actually hold up, and where they break.

## What is in this repo

- **10-client FL simulation** on FashionMNIST (Flower + Ray, PyTorch CNN with 421,642 parameters)
- **Two attacks**
  - Update-scaling: flip and boost the update (canonical, manual 1.2×–7×, stealth target-norm)
  - Label-flipping: train on swapped labels (update size stays normal)
- **Two custom defenses**
  - **Trust-Score + TrustTracker** (size check vs scaling): coordinate-wise median, flag if distance > 2.5× typical or norm > 1.8× median norm, ban after 3 flags in a 10-round window
  - **Custom Multi-Krum v3** (angle check vs label-flipping): cosine distance, EMA smoothing, dynamic largest-gap split (no fixed attacker count), collusion check, exclusion after 3 consecutive flags
- **Automated sweeps** over attacker fractions with disk-synced configs and GPU cleanup
- **14-column CSV telemetry logger** and a **5-tab Streamlit dashboard** (Accuracy, Comparison Grid, Clients & Detection, Client Space, Robustness Sweep)

## Results (FashionMNIST, 10 clients, single run per setting)

**Pair 1: Update-scaling vs Trust-Score (40% malicious)**

| Setup | Final accuracy |
|---|---|
| Clean FedAvg (no attack) | 88.5% |
| FedAvg under attack | 10.0% |
| Trust-Score under attack (canonical, 1.2×–7×, stealth) | 87.1% – 88.5% |

Attackers flagged in Round 1 and banned by Round 3, with zero honest clients wrongly banned. At 70% attackers Trust-Score fails (1.4% on the live dashboard run), because attackers become the majority and define the median.

![Pair 1 results](NexusFL_repo_starter/NexusFL/docs/images/pair1_results.png)

**Pair 2: Label-flipping vs Multi-Krum v3**

| Malicious | FedAvg | Built-in Krum (f=3) | Custom Multi-Krum v3 |
|---|---|---|---|
| 10% | 91.2% | 89.8% | 90.4% |
| 20% | 88.0% | 79.9% | 91.4% |
| 30% | 79.8% | 52.8% | 89.3% |
| 40% | 58.8% | 10.1% | 91.6% |

At 40%, Multi-Krum v3 beats built-in Krum by 81.5 percentage points. Trade-off: the conservative `min_keep = 6` setting temporarily flagged 4 honest clients in the live run while catching 4/4 attackers.

![Pair 2 results](NexusFL_repo_starter/NexusFL/docs/images/pair2_results.png)

## Dashboard

![Accuracy tab](NexusFL_repo_starter/NexusFL/docs/images/dashboard_accuracy.png))
![Clients and Detection tab](NexusFL_repo_starter/NexusFL/docs/images/dashboard_clients_detection.png)

## Repository structure

```
NexusFL/
├── fashionmnist-update-trust.ipynb   # Pair 1: update-scaling attack vs Trust-Score defense (model, data, attack, defense, sweep)
├── fashionmnist-label-krum.ipynb     # Pair 2: label-flipping attack vs Custom Multi-Krum v3 (model, data, attack, defense, sweep)
├── dashboard-nexusfl.ipynb           # Streamlit dashboard (5 tabs), launched from Kaggle via a cloudflared tunnel
├── loader.py                         # reads and caches the CSV logs for the dashboard
├── real_runs_pair1.csv               # Pair 1 telemetry logs (14 columns per client per round)
├── real_runs_pair1.1.csv             # Pair 1 additional run logs
├── real_runs_pair2.csv               # Pair 2 telemetry logs
├── results/                          # extra result files
├── docs/                             # report, slides, images
├── requirements.txt
└── README.md
```

The attacks (`scaling_attack`, `LabelFlippingDataset`), defenses (`TrustDefenseStrategy`, `TrustTracker`, `MultiKrumStrategy v3`), the logger (`LoggingStrategy`) and the sweep runners are defined inside the two experiment notebooks.

## Setup and usage

The experiments were run as Kaggle notebooks on a free Tesla T4 GPU.

1. Upload the notebooks to Kaggle, turn on the **GPU T4** accelerator, and enable internet.
2. Run `fashionmnist-update-trust.ipynb` (Pair 1) and `fashionmnist-label-krum.ipynb` (Pair 2). Each notebook installs its own dependencies, runs the attacker-fraction sweep (about 45-90 s per run) and writes the CSV logs.
3. Run `dashboard-nexusfl.ipynb`, keeping `loader.py` and the CSV files in the same working directory. It starts the Streamlit dashboard and shares it through a `cloudflared` tunnel.

To run locally instead:

```bash
git clone https://github.com/MANASWI-MENDHEKAR/NexusFL.git
cd NexusFL
pip install -r requirements.txt
jupyter notebook
```
## How the system works

1. The server sends the global model to 10 clients.
2. Honest clients train normally; malicious clients scale or label-flip.
3. The **defense layer** inspects all updates, flags suspicious ones and excludes repeat offenders.
4. Accepted updates are averaged (FedAvg) into the next global model.
5. `LoggingStrategy` records 14 metrics per client per round to CSV; the dashboard reads those files.

Design rule: use a **magnitude** check against scaling, an **angle** check against label-flipping, and **remember** clients across rounds.

## Limitations

- Needs an honest majority (Trust-Score fails at 70% attackers)
- Evenly split (IID) FashionMNIST only; non-IID data not yet evaluated
- Simulated on one T4 GPU node, not separate machines
- Single seed per setting; ALIE and Bulyan not yet tested

## Future work

- Pair 3: ALIE stealth attack vs Bulyan defense
- Non-IID data splitter and FLTrust-style root-data defense
- DP-SGD and multi-node deployment

## Team

| Name | Role |
|---|---|
| Manaswi Mendhekar | Defenses (TrustDefenseStrategy, TrustTracker, Multi-Krum v3), logger and dashboard |
| Shubhangi Pandey | FL simulation, attacks, sweep runners and baselines |

Supervised by Mr. Siddharth Meshram, Assistant Professor, Department of Computer Science and Engineering, CSVTU.

## References

1. McMahan et al., "Communication-efficient learning of deep networks from decentralized data," AISTATS 2017.
2. Blanchard et al., "Machine learning with adversaries: Byzantine tolerant gradient descent," NeurIPS 2017.
3. Bagdasaryan et al., "How to backdoor federated learning," AISTATS 2020.
4. Tolpegin et al., "Data poisoning attacks against federated learning systems," ESORICS 2020.
5. Beutel et al., "Flower: A friendly federated learning research framework," arXiv:2007.14390.
6. Baruch et al., "A little is enough: Circumventing defenses for distributed learning," NeurIPS 2019.
7. El Mhamdi et al., "The hidden vulnerability of distributed learning in Byzantium," ICML 2018.
8. Cao et al., "FLTrust: Byzantine-robust federated learning via trust bootstrapping," NDSS 2021.
9. Xiao et al., "Fashion-MNIST," arXiv:1708.07747, 2017.

## License

MIT, see [LICENSE](LICENSE).
