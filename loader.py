import glob, os
import pandas as pd

PREFER = "real_runs_pair1.1.csv"   # copy to keep when a run is in two files

def load_runs(folder):
    files = sorted(glob.glob(f"{folder}/real_runs*.csv"))
    parts = []
    for f in files:
        d = pd.read_csv(f)
        d["src"] = os.path.basename(f)
        d["pref"] = (d["src"] == PREFER).astype(int)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    # preferred file's rows come first, so drop_duplicates keeps them
    df = df.sort_values("pref", ascending=False)
    df = df.drop_duplicates(subset=["run_id", "round", "client_id"])
    df = df.drop(columns=["pref"])
    for c in ["is_malicious", "flagged", "excluded"]:
        df[c] = df[c].astype(bool)
    return df.sort_values(["run_id", "round", "client_id"]).reset_index(drop=True)

def run_summary(df):
    return (df.groupby("run_id")
              .agg(pair=("pair", "first"), defense=("defense", "first"),
                   attack=("attack", "first"),
                   frac=("malicious_fraction", "first"),
                   rounds=("round", "max"),
                   final_acc=("accuracy", "last"))
              .reset_index())
