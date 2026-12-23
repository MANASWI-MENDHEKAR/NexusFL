import sys
sys.path.insert(0, "/kaggle/working/dashboard")
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from loader import load_runs

DATA = "/kaggle/input/datasets/manaswimendhekar/nexusfl-data"

LABELS = {"fedavg": "FedAvg (no defense)", "builtin_krum": "Built-in Krum",
          "trust_score": "Trust-score", "custom_v3": "Custom Multi-Krum v3"}
COLORS = {"FedAvg (no defense)": "#e74c3c", "Built-in Krum": "#f39c12",
          "Trust-score": "#3498db", "Custom Multi-Krum v3": "#2ecc71"}

st.set_page_config(page_title="NexusFL", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"]{background:#f6f8fb;border:1px solid #e3e8ef;
  border-radius:12px;padding:14px 18px}
.block-container{padding-top:2rem}
</style>""", unsafe_allow_html=True)


@st.cache_data
def get_data():
    d = load_runs(DATA)
    d["attack_mode"] = d["attack"].str.replace(r"_frac[\d.]+$", "", regex=True)
    d["defense_label"] = d["defense"].map(LABELS).fillna(d["defense"])
    return d


def style(fig, h=380):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.12, title=None))
    return fig


df = get_data()

# ---------------- sidebar ----------------
st.sidebar.title("🛡️ NexusFL")
pair = st.sidebar.selectbox("Pair", sorted(df["pair"].unique()))
d1 = df[df["pair"] == pair]
mode = st.sidebar.selectbox("Attack", sorted(d1["attack_mode"].unique()))
d2 = d1[d1["attack_mode"] == mode]
frac = st.sidebar.selectbox("Malicious fraction",
                            sorted(d2["malicious_fraction"].unique()),
                            format_func=lambda f: f"{int(round(f * 100))}%")
all_defs = sorted(d2["defense"].unique())
defs = st.sidebar.multiselect("Defenses", all_defs, default=all_defs,
                              format_func=lambda d: LABELS.get(d, d))
if not defs:
    st.warning("Pick at least one defense in the sidebar.")
    st.stop()

d2 = d2[d2["defense"].isin(defs)]
sel = d2[d2["malicious_fraction"] == frac]
st.sidebar.download_button("⬇ Download this view (CSV)",
                           sel.to_csv(index=False), "nexusfl_view.csv")

# ---------------- header + KPI cards ----------------
st.title("NexusFL: Attack-Defense Testbed")
st.caption(f"{pair}  ·  {mode}  ·  {int(round(frac * 100))}% malicious clients")

acc = sel.groupby(["defense", "round"], as_index=False)["accuracy"].first()
final = acc.sort_values("round").groupby("defense")["accuracy"].last()
base = final.get("fedavg")

cols = st.columns(len(final))
for col, (d, a) in zip(cols, final.items()):
    delta = None
    if base is not None and d != "fedavg":
        delta = f"{(a - base) * 100:+.1f} pts vs FedAvg"
    col.metric(LABELS.get(d, d), f"{a:.1%}", delta)

if base is not None:
    for d, a in final.items():
        if d != "fedavg" and a < base - 0.05:
            st.warning(f"{LABELS.get(d, d)} did worse than no defense here "
                       f"({a:.1%} vs {base:.1%}).")

# ---------------- tabs ----------------
t1, t5, t2, t3, t4 = st.tabs(["📈 Accuracy", "🏁 Comparison grid",
                              "🔍 Clients & detection", "🗺️ Client space",
                              "🧪 Robustness sweep"])

with t1:
    a = acc.copy()
    a["Defense"] = a["defense"].map(LABELS).fillna(a["defense"])
    fig = px.line(a, x="round", y="accuracy", color="Defense",
                  color_discrete_map=COLORS, markers=True)
    fig.for_each_trace(lambda t: t.update(line_dash="dash")
                       if t.name == LABELS["fedavg"] else None)
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(style(fig, 420), use_container_width=True)
    st.caption("Pair 1 runs 10 rounds, pair 2 runs 12. Dashed = no defense.")

with t5:
    gd = d1[(d1["malicious_fraction"] == frac) & d1["defense"].isin(defs)]
    ga = gd.groupby(["attack_mode", "defense", "round"],
                    as_index=False)["accuracy"].first()
    gf = (ga.sort_values("round").groupby(["attack_mode", "defense"],
                                          as_index=False).last())
    gf["Defense"] = gf["defense"].map(LABELS).fillna(gf["defense"])
    piv = gf.pivot(index="attack_mode", columns="Defense", values="accuracy")
    hg = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns),
                              y=list(piv.index), zmin=0, zmax=1,
                              colorscale="RdYlGn", xgap=3, ygap=3,
                              texttemplate="%{z:.0%}", hoverongaps=False,
                              colorbar=dict(title="accuracy", tickformat=".0%")))
    hg.update_yaxes(autorange="reversed", type="category")
    hg.update_xaxes(side="top", type="category")
    st.plotly_chart(style(hg, 120 + 55 * len(piv)), use_container_width=True)
    st.caption(f"Final accuracy for every attack x defense in this pair at "
               f"{int(round(frac * 100))}% malicious clients. "
               "Blank = that combination was not run.")

with t2:
    sig_defs = [d for d in defs
                if sel[sel["defense"] == d]["signal"].notna().any()]
    if not sig_defs:
        st.info("None of the selected defenses logs a per-client signal.")
    else:
        pick = st.selectbox("Defense", sig_defs,
                            format_func=lambda d: LABELS.get(d, d), key="cd")
        cd = sel[sel["defense"] == pick].copy()
        is_mal = cd.groupby("client_id")["is_malicious"].any()
        order = sorted(is_mal.index, key=lambda c: (not is_mal[c], c))
        names = {c: f"Client {c}" + (" ⚠" if is_mal[c] else "") for c in order}

        mal = cd[cd["is_malicious"]]
        fl, ex = mal[mal["flagged"]], mal[mal["excluded"]]
        fp = cd[(~cd["is_malicious"]) & cd["flagged"]]["client_id"].nunique()
        k = st.columns(4)
        k[0].metric("Malicious caught",
                    f"{fl['client_id'].nunique()} / {mal['client_id'].nunique()}")
        k[1].metric("First flagged in round",
                    int(fl["round"].min()) if len(fl) else "never")
        k[2].metric("First excluded in round",
                    int(ex["round"].min()) if len(ex) else "never")
        k[3].metric("Honest clients wrongly flagged", fp)

        sname = cd["signal_name"].iloc[0]
        z = cd.pivot_table(index="client_id", columns="round", values="signal")
        z = z.loc[order]
        if sname == "cumulative_flags":
            scale, title = "Reds", "Cumulative flags (higher = more suspicious)"
        else:
            scale, title = "RdYlGn", "Trust score (low = suspicious)"
        h1 = go.Figure(go.Heatmap(z=z.values, x=z.columns,
                                  y=[names[c] for c in z.index],
                                  colorscale=scale,
                                  colorbar=dict(title=None)))
        h1.update_yaxes(autorange="reversed", type="category")
        h1.update_xaxes(title="round", dtick=1)
        h1.update_layout(title=title)
        st.plotly_chart(style(h1, 360), use_container_width=True)

        cd["status"] = 0
        cd.loc[cd["flagged"], "status"] = 1
        cd.loc[cd["excluded"], "status"] = 2
        s = cd.pivot_table(index="client_id", columns="round",
                           values="status", aggfunc="max").loc[order]
        cs = [[0, "#e5e7eb"], [1/3, "#e5e7eb"], [1/3, "#f39c12"],
              [2/3, "#f39c12"], [2/3, "#e74c3c"], [1, "#e74c3c"]]
        h2 = go.Figure(go.Heatmap(z=s.values, x=s.columns,
                                  y=[names[c] for c in s.index],
                                  colorscale=cs, zmin=0, zmax=2,
                                  showscale=False))
        h2.update_yaxes(autorange="reversed", type="category")
        h2.update_xaxes(title="round", dtick=1)
        h2.update_layout(title="Status timeline")
        st.plotly_chart(style(h2, 360), use_container_width=True)
        st.caption("⚠ = truly malicious client.  Grey = normal, "
                   "orange = flagged, red = excluded.")

with t3:
    pick3 = st.selectbox("Defense", defs,
                         format_func=lambda d: LABELS.get(d, d), key="pca")
    pc = sel[sel["defense"] == pick3].copy()
    r = st.slider("Round", int(pc["round"].min()), int(pc["round"].max()),
                  int(pc["round"].max()))
    pc["Client type"] = pc["is_malicious"].map({True: "Malicious", False: "Honest"})
    pc["Flag"] = pc["flagged"].map({True: "Flagged", False: "Not flagged"})
    now = pc[pc["round"] == r]
    fig = px.scatter(now, x="pca_x", y="pca_y", color="Client type",
                     symbol="Flag", hover_data=["client_id", "update_norm"],
                     color_discrete_map={"Malicious": "#e74c3c",
                                         "Honest": "#3498db"})
    fig.update_traces(marker=dict(size=14))
    xr = [pc["pca_x"].min() - 1, pc["pca_x"].max() + 1]
    yr = [pc["pca_y"].min() - 1, pc["pca_y"].max() + 1]
    fig.update_xaxes(range=xr, title="PCA 1")
    fig.update_yaxes(range=yr, title="PCA 2")
    st.plotly_chart(style(fig, 460), use_container_width=True)
    st.caption("Each dot is a client's update. Malicious clients drifting "
               "away from the honest cluster is what the defenses detect. "
               "Axes are fixed across rounds so you can slide through time.")

with t4:
    g = d2.groupby(["defense", "malicious_fraction", "round"],
                   as_index=False)["accuracy"].first()
    g = (g.sort_values("round").groupby(["defense", "malicious_fraction"],
                                        as_index=False).last())
    g["Defense"] = g["defense"].map(LABELS).fillna(g["defense"])
    if g["malicious_fraction"].nunique() < 2:
        st.info("This attack was only run at one malicious fraction.")
    else:
        fig = px.line(g, x="malicious_fraction", y="accuracy", color="Defense",
                      color_discrete_map=COLORS, markers=True)
        fig.for_each_trace(lambda t: t.update(line_dash="dash")
                           if t.name == LABELS["fedavg"] else None)
        fig.update_yaxes(range=[0, 1], tickformat=".0%",
                         title="final accuracy")
        fig.update_xaxes(tickformat=".0%", title="malicious fraction")
        st.plotly_chart(style(fig, 420), use_container_width=True)
        st.caption("Shows where each defense breaks as attackers increase.")
