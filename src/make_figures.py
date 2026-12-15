"""
Step 4 - Statistics, tables (LaTeX) and figures for the paper.
Reads results/*.csv, writes figures/*.pdf and paper tables to results/tables/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import EPS, FIG, PROC, RES, ROOT, load, period
from dps import NF
from energy import energy_table, routing
from train_eval import EMPTY_F, EMPTY_Y, last_value, simulate_model, time_feats

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 200, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3})
TAB = RES / "tables"
TAB.mkdir(exist_ok=True)
MAIN = ["Last-Value", "NLMS", "DBP", "Ridge-OL", "MLP-OL", "Ridge-CL", "MLP-CL"]
STYLE = {"Last-Value": ("k", "o", "--"), "NLMS": ("tab:orange", "s", "--"), "DBP": ("tab:green", "^", "--"),
         "Ridge-OL": ("tab:gray", "v", ":"), "MLP-OL": ("tab:brown", "D", ":"),
         "Ridge-CL": ("tab:blue", "P", "-"), "MLP-CL": ("tab:red", "*", "-")}
VARNAME = {"temp": "Temperature", "hum": "Humidity"}
UNIT_TEX = {"temp": r"$^\circ$C", "hum": r"\%RH"}


def per_method_seed(pm):
    g = pm.groupby(["var", "eps", "method", "seed"]).agg(n=("n", "sum"), tx=("tx", "sum"), sse=("sse", "sum"),
                                                          sae=("sae", "sum"), maxe=("maxe", "max"))
    g["TR"] = g.tx / g.n
    g["RMSE"] = np.sqrt(g.sse / g.n)      # transmitted samples contribute zero error
    g["MAE"] = g.sae / g.n
    return g.reset_index()


def summary(pm):
    g = per_method_seed(pm)
    s = g.groupby(["var", "eps", "method"]).agg(TR=("TR", "mean"), TR_sd=("TR", "std"), RMSE=("RMSE", "mean"),
                                                 MAE=("MAE", "mean"), maxe=("maxe", "max"),
                                                 seeds=("seed", "nunique")).reset_index()
    return s.fillna({"TR_sd": 0.0})


def fig_tr_vs_eps(s):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35))
    for ax, var in zip(axes, ["temp", "hum"]):
        for m in MAIN:
            d = s[(s["var"] == var) & (s.method == m)].sort_values("eps")
            c, mk, ls = STYLE[m]
            ax.errorbar(d.eps, 100 * d.TR, yerr=100 * d.TR_sd, color=c, marker=mk, ls=ls, ms=4, lw=1,
                        capsize=2, label=m)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "2357" else ""))
        ax.set_xlabel(f"Error bound $\\varepsilon$ ({'°C' if var == 'temp' else '%RH'})")
        ax.set_ylabel("Transmission rate (%)")
        ax.set_title(VARNAME[var])
    axes[1].legend(ncol=2, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_tr_vs_eps.pdf")
    plt.close(fig)


def fig_topology():
    split = json.loads((PROC / "split.json").read_text())
    motes = split["motes"]
    G, gw, paths, parent = routing(motes)
    loc = pd.read_csv(ROOT / "data" / "raw" / "mote_locs.txt", sep=" ", header=None, names=["m", "x", "y"]).set_index("m")
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for a, b in G.edges:
        ax.plot(*zip(loc.loc[a], loc.loc[b]), color="0.85", lw=0.3, zorder=1)
    for m, p in parent.items():
        ax.annotate("", xy=loc.loc[p], xytext=loc.loc[m],
                    arrowprops=dict(arrowstyle="->", color="tab:blue", lw=0.8), zorder=2)
    others = [m for m in loc.index if m not in motes]
    ax.scatter(loc.loc[motes, "x"], loc.loc[motes, "y"], s=12, c="tab:blue", zorder=3, label="Mote (kept)")
    ax.scatter(loc.loc[others, "x"], loc.loc[others, "y"], s=12, facecolors="none", edgecolors="0.4", zorder=3,
               label="Mote (excluded)")
    ax.scatter(*loc.loc[gw], s=60, marker="*", c="tab:red", zorder=4, label=f"Gateway (mote {gw})")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=6)
    ax.grid(False)
    fig.savefig(FIG / "fig_topology.pdf")
    plt.close(fig)
    hops = [len(paths[m]) - 1 for m in motes if m != gw]
    return dict(gateway=gw, edges=G.number_of_edges(), mean_hops=float(np.mean(hops)), max_hops=int(max(hops)))


def fig_example_trace():
    """Reconstruction of one mote over one test day with Last-Value and MLP-CL
    (MLP-CL is re-trained here with seed 0 exactly as in train_eval)."""
    from train_eval import fit_mlp, train_closed_loop
    tun = pd.read_csv(RES / "tuning.csv")
    var, eps = "temp", 0.2
    t = tun[(tun["var"] == var) & (tun.method == "MLP-CL")].sort_values("val_tr").iloc[0]
    H = int(t.config.split(",")[0].split("=")[1])
    k = t.config.split("clip=")[1]
    clip = None if k == "None" else float(k) * eps
    df, split = load(var)
    trd, te = period(df, split, "train"), period(df, split, "test")
    pk = train_closed_loop(trd, eps, lambda X, y: fit_mlp(X, y, clip=clip, seed=0, hidden=H), 0)
    day = te[(te.index >= "2004-03-13") & (te.index < "2004-03-14")]
    mote = day.notna().sum().idxmax()
    x = np.ascontiguousarray(day[mote].to_numpy(float))
    s, c = time_feats(day.index)

    def recon(p):
        # replay to obtain reconstructed series and transmission instants
        from dps import P
        rec, txs = np.full(len(x), np.nan), []
        F, Y = np.zeros((len(x), NF)), np.zeros(len(x))
        out, _ = simulate_model(x, s, c, eps, p.kind, p.mu, p.sd, p.W1, p.b1, p.W2, p.b2, EMPTY_F, EMPTY_Y, False)
        # step-by-step python replay (same arithmetic) for plotting
        hist, nh = np.zeros(P), 0
        tx1v, tx1t, tx2v, tx2t = 0.0, 0, 0.0, -1
        for i, v in enumerate(x):
            if np.isnan(v):
                nh = 0
                continue
            if nh < P:
                hist = np.roll(hist, 1); hist[0] = v; nh += 1
                tx2v, tx2t, tx1v, tx1t = tx1v, tx1t, v, i
                if nh == 1:
                    tx2v, tx2t = v, i - 1
                rec[i] = v; txs.append(i)
                continue
            f = np.concatenate([hist[1:] - hist[0], [s[i], c[i], np.log1p(i - tx1t),
                                (tx1v - tx2v) / max(1, tx1t - tx2t), hist[0] - tx1v]])
            z = (f - p.mu) / p.sd
            h = z @ p.W1 + p.b1
            d = h[0] if p.kind == 0 else np.maximum(h, 0) @ p.W2 + p.b2[0]
            pred = hist[0] + d
            if abs(v - pred) > eps:
                hist = np.roll(hist, 1); hist[0] = v
                tx2v, tx2t, tx1v, tx1t = tx1v, tx1t, v, i
                rec[i] = v; txs.append(i)
            else:
                hist = np.roll(hist, 1); hist[0] = pred
                rec[i] = pred
        assert len(txs) == int(out[1]), (len(txs), out[1])
        return rec, txs

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True)
    hrs = (day.index - day.index[0]).total_seconds() / 3600
    for ax, (name, p) in zip(axes, [("Last-Value", last_value()), ("MLP-CL", pk)]):
        rec, txs = recon(p)
        ax.plot(hrs, x, color="0.6", lw=1.6, label="True reading")
        ax.plot(hrs, rec, color=STYLE[name][0], lw=0.8, label="Sink reconstruction")
        ax.scatter(hrs[txs], x[txs], s=5, color="k", zorder=3, label=f"Transmissions ({len(txs)})")
        ax.set_ylabel("Temperature (°C)")
        ax.set_title(f"{name}, mote {mote}, $\\varepsilon$ = {eps} °C", fontsize=8)
        ax.legend(loc="upper left", fontsize=6)
    axes[1].set_xlabel("Hours since 2004-03-13 00:00")
    fig.tight_layout()
    fig.savefig(FIG / "fig_trace.pdf")
    plt.close(fig)
    return dict(mote=int(mote))


def fig_cl_iterations():
    cl = pd.read_csv(RES / "cl_iterations.csv")
    cl["var"] = cl.tag.str.split("/").str[0]
    cl["model"] = cl.tag.str.split("/").str[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1))
    for ax, var in zip(axes, ["temp", "hum"]):
        d = cl[cl["var"] == var]
        epsv = EPS[var][2]
        df_, split_ = load(var)
        from train_eval import sim_model, tr as tr_rate
        lv = 100 * tr_rate(sim_model(period(df_, split_, "val"), epsv, last_value()))
        for model, col in [("Ridge-CL", "tab:blue"), ("MLP-CL", "tab:red")]:
            e = d[(d.model == model) & (d.eps == epsv)].groupby("iteration").val_tr.agg(["mean", "std"])
            ax.errorbar([0] + list(e.index), [lv] + list(100 * e["mean"]), yerr=[0] + list(100 * e["std"]),
                        color=col, marker="o", ms=3, capsize=2, label=model)
        ax.axhline(lv, color="k", ls="--", lw=0.8, label="Last-Value (round 0)")
        ax.set_xlabel("Closed-loop training round")
        ax.set_ylabel("Validation TR (%)")
        ax.set_title(f"{VARNAME[var]}, $\\varepsilon$ = {epsv} {'°C' if var == 'temp' else '%RH'}")
        ax.set_xticks([0] + sorted(d.iteration.unique()))
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "2357" else ""))
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig_cl_iterations.pdf")
    plt.close(fig)


def fig_per_mote(pm):
    """Per-mote relative TR change of MLP-CL (seed-mean) w.r.t. the best baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1))
    stats = []
    for ax, var in zip(axes, ["temp", "hum"]):
        data, labels = [], []
        for eps in EPS[var]:
            d = pm[(pm["var"] == var) & (pm.eps == eps)]
            t = d.groupby(["method", "mote"]).apply(lambda g: g.tx.sum() / g.n.sum(), include_groups=False).unstack(0)
            base = t[["Last-Value", "NLMS", "DBP"]].mean().idxmin()
            rel = 100 * (t["MLP-CL"] - t[base]) / t[base]
            data.append(rel.values)
            labels.append(f"{eps}\n({base})")
            p = wilcoxon(t["MLP-CL"], t[base]).pvalue
            pr = wilcoxon(t["Ridge-CL"], t[base]).pvalue
            stats.append(dict(var=var, eps=eps, best_baseline=base, median_rel_change=float(np.median(rel)),
                              frac_motes_improved=float((rel < 0).mean()), p_wilcoxon=float(p),
                              ridge_median_rel=float(np.median(100 * (t["Ridge-CL"] - t[base]) / t[base])),
                              ridge_p=float(pr), n_motes=len(rel)))
        ax.boxplot(data, tick_labels=labels, showfliers=True, flierprops=dict(markersize=2))
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("TR change vs. best baseline (%)")
        ax.set_xlabel(f"$\\varepsilon$ ({'°C' if var == 'temp' else '%RH'}) (best baseline)")
        ax.set_title(f"{VARNAME[var]}: MLP-CL per mote")
        ax.tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_mote.pdf")
    plt.close(fig)
    return pd.DataFrame(stats)


def fig_energy(en):
    m = en.groupby(["var", "eps", "method"])[["total_J_day", "max_J_day"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.2))
    for ax, var in zip(axes, ["temp", "hum"]):
        d = m[m["var"] == var]
        eps_list = EPS[var]
        meths = ["Last-Value", "NLMS", "DBP", "Ridge-CL", "MLP-CL"]
        w = 0.8 / len(meths)
        for i, me in enumerate(meths):
            v = [d[(d.eps == e) & (d.method == me)].max_J_day.iloc[0] for e in eps_list]
            ax.bar(np.arange(len(eps_list)) + (i - 2) * w, v, w, color=STYLE[me][0], label=me)
        ax.set_xticks(range(len(eps_list)), [str(e) for e in eps_list])
        ax.set_xlabel(f"$\\varepsilon$ ({'°C' if var == 'temp' else '%RH'})")
        ax.set_ylabel("Bottleneck-node energy (J/day)")
        ax.set_title(VARNAME[var])
    axes[0].legend(ncol=2, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_energy.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------ LaTeX tables
def fmt(v, d=2):
    return f"{v:.{d}f}"


def table_main(s, stats):
    lines = []
    for var in ["temp", "hum"]:
        for eps in EPS[var]:
            d = s[(s["var"] == var) & (s.eps == eps)].set_index("method")
            best = d.loc[MAIN, "TR"].idxmin()
            cells = []
            for m in MAIN:
                tr = 100 * d.loc[m, "TR"]
                txt = fmt(tr) if d.loc[m, "seeds"] == 1 else f"{fmt(tr)}$\\pm${fmt(100 * d.loc[m, 'TR_sd'])}"
                cells.append(f"\\textbf{{{txt}}}" if m == best else txt)
            lines.append(f"{'T' if var == 'temp' else 'H'} & {eps} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    (TAB / "main_tr.tex").write_text("\n".join(lines[:-1]) + "\n")


def table_rmse(s):
    lines = []
    for var in ["temp", "hum"]:
        for eps in EPS[var]:
            d = s[(s["var"] == var) & (s.eps == eps)].set_index("method")
            cells = [fmt(d.loc[m, "RMSE"], 3) for m in ["Last-Value", "NLMS", "DBP", "Ridge-CL", "MLP-CL"]]
            mx = d.loc[MAIN, "maxe"].max()
            lines.append(f"{'T' if var == 'temp' else 'H'} & {eps} & " + " & ".join(cells) + f" & {fmt(mx, 3)}" + r" \\")
        lines.append(r"\midrule")
    (TAB / "rmse.tex").write_text("\n".join(lines[:-1]) + "\n")


def table_ablation(s):
    rows = ["Ridge-OL", "Ridge-CL-lag", "Ridge-CL", "MLP-OL", "MLP-CL-lag", "MLP-CL", "MLP-CL-int8"]
    picks = [("temp", 0.1), ("temp", 0.2), ("temp", 0.5), ("hum", 0.5), ("hum", 1.0)]
    lines = []
    for m in rows:
        cells = []
        for var, eps in picks:
            d = s[(s["var"] == var) & (s.eps == eps)].set_index("method")
            cells.append(f"{fmt(100 * d.loc[m, 'TR'])}")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    (TAB / "ablation.tex").write_text("\n".join(lines) + "\n")


def table_energy():
    """Total and bottleneck-node energy (J/day) at the nominal 20 cycles/MAC, plus
    the method with the lowest energy for every assumed cycles-per-MAC value."""
    es = pd.read_csv(RES / "energy_sensitivity.csv")
    m = es.groupby(["cycles_per_mac", "var", "eps", "method"])[["total_J_day", "max_J_day"]].mean().reset_index()
    meths = ["Periodic", "Last-Value", "NLMS", "DBP", "Ridge-CL", "MLP-CL"]
    cand = meths[1:]
    lines = []
    for var, eps in [("temp", 0.1), ("temp", 0.2), ("temp", 0.5), ("hum", 0.5), ("hum", 1.0), ("hum", 2.0)]:
        d = m[(m.cycles_per_mac == 20) & (m["var"] == var) & (m.eps == eps)].set_index("method")
        bt, bm = d.loc[cand, "total_J_day"].idxmin(), d.loc[cand, "max_J_day"].idxmin()
        cells = []
        for me in meths:
            t, x = d.loc[me, "total_J_day"], d.loc[me, "max_J_day"]
            ts = f"\\textbf{{{t:.2f}}}" if me == bt else f"{t:.2f}"
            xs = f"\\textbf{{{x:.3f}}}" if me == bm else f"{x:.3f}"
            cells.append(f"{ts}/{xs}")
        lines.append(f"{'T' if var == 'temp' else 'H'} & {eps} & " + " & ".join(cells) + r" \\")
    (TAB / "energy.tex").write_text("\n".join(lines) + "\n")
    rows = []
    for c in [0, 10, 20, 50]:
        d = m[m.cycles_per_mac == c]
        wt = wb = 0
        n = 0
        for (var, eps), g in d.groupby(["var", "eps"]):
            g = g.set_index("method").loc[cand]
            wt += g.total_J_day.idxmin() == "MLP-CL"
            wb += g.max_J_day.idxmin() == "MLP-CL"
            n += 1
        rows.append(f"{c} & {wt}/{n} & {wb}/{n} \\\\")
    (TAB / "energy_sens.tex").write_text("\n".join(rows) + "\n")


def main():
    pm = pd.read_csv(RES / "per_mote.csv")
    s = summary(pm)
    s.to_csv(RES / "summary.csv", index=False)
    en, info = energy_table(pm)
    en.to_csv(RES / "energy.csv", index=False)
    sens = []
    for cpm in [0, 10, 20, 50]:
        e2, _ = energy_table(pm, cpm)
        e2["cycles_per_mac"] = cpm
        sens.append(e2)
    pd.concat(sens).to_csv(RES / "energy_sensitivity.csv", index=False)
    topo = fig_topology()
    fig_tr_vs_eps(s)
    fig_cl_iterations()
    stats = fig_per_mote(pm)
    stats.to_csv(RES / "per_mote_stats.csv", index=False)
    fig_energy(en)
    tr_info = fig_example_trace()
    table_main(s, stats)
    table_rmse(s)
    table_ablation(s)
    table_energy()
    meta = dict(topology=topo, trace=tr_info)
    (RES / "figure_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    print(stats.round(4).to_string())


if __name__ == "__main__":
    main()
