# NexusFL: Real-Time Attack-Defense Testbed for Federated Learning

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

![Pair 1 results](docs/images/pair1_results.png)

**Pair 2: Label-flipping vs Multi-Krum v3**

| Malicious | FedAvg | Built-in Krum (f=3) | Custom Multi-Krum v3 |
|---|---|---|---|
| 10% | 91.2% | 89.8% | 90.4% |
| 20% | 88.0% | 79.9% | 91.4% |
| 30% | 79.8% | 52.8% | 89.3% |
| 40% | 58.8% | 10.1% | 91.6% |

At 40%, Multi-Krum v3 beats built-in Krum by 81.5 percentage points. Trade-off: the conservative `min_keep = 6` setting temporarily flagged 4 honest clients in the live run while catching 4/4 attackers.

![Pair 2 results](docs/images/pair2_results.png)

## Dashboard

![Accuracy tab](docs/images/dashboard_accuracy.png)
![Clients and Detection tab](docs/images/dashboard_clients_detection.png)

## Repository structure

> TODO: adjust this tree to match your actual folders before publishing.

```
NexusFL/
├── model.py                  # 8-layer CNN
├── dataset.py                # FashionMNIST loading and client partitions
├── attacks/
│   ├── scaling_attack.py     # update-scaling (canonical / manual / stealth)
│   └── label_flip.py         # LabelFlippingDataset
├── trust_score.py            # Trust-Score + TrustTracker (Pair 1)
├── strategy.py               # TrustDefenseStrategy (Flower strategy)
├── multi_krum.py             # Custom Multi-Krum v3 logic (Pair 2)
├── multi_krum_strategy.py    # MultiKrumStrategy (Flower strategy)
├── nexusfl_logger.py         # LoggingStrategy, 14-column CSV logger, PCA
├── sweep_pair1.py            # automated sweep, Pair 1
├── sweep_pair2.py            # automated sweep, Pair 2
├── dashboard/
│   ├── app.py                # Streamlit dashboard (5 tabs)
│   └── loader.py             # reads and caches the CSV logs
├── results/                  # real_runs_pair1.csv, real_runs_pair1.1.csv, real_runs.csv
├── docs/                     # report, slides, images
├── requirements.txt
└── README.md
```

## Setup and usage

> TODO: confirm these commands against your code before publishing.

```bash
git clone https://github.com/<your-username>/NexusFL.git
cd NexusFL
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run an experiment sweep (a GPU is recommended; one 10-client, 10-12 round run takes about 45-90 s on a Kaggle T4):

```bash
python sweep_pair1.py     # update-scaling vs Trust-Score
python sweep_pair2.py     # label-flipping vs Multi-Krum v3
```

Launch the dashboard on the logged CSVs:

```bash
streamlit run dashboard/app.py
```

To share it from a notebook (e.g. Kaggle), expose the Streamlit port with a `cloudflared` tunnel.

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
