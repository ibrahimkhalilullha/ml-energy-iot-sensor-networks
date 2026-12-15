"""
Step 3 - Energy model.

Radio: Chipcon/TI CC2420 (IEEE 802.15.4, 250 kbit/s) as used on TelosB motes.
    TX current 17.4 mA at 0 dBm, RX current 18.8 mA (datasheet), supply 3.0 V.
MCU: TI MSP430F1611, 330 uA at 1 MHz / 2.2 V in active mode (datasheet)
    -> 0.726 nJ per clock cycle.  Cycles per multiply-accumulate are an
    ASSUMPTION (CYCLES_PER_MAC), varied in a sensitivity analysis.

Routing: shortest-ETX tree over the measured IBRL link-delivery probabilities
(connectivity.txt).  A link i-j is usable if p_ij >= P_MIN and p_ji >= P_MIN,
ETX_ij = 1 / (p_ij * p_ji) (De Couto et al., 2003).  The gateway is the mote
that minimises the sum of ETX path costs to all kept motes (graph median); it
is assumed mains-powered.  Every data attempt is acknowledged; the expected
number of attempts on a hop is its ETX.
"""
import json

import networkx as nx
import numpy as np
import pandas as pd

from common import PROC, RES, ROOT

V_RADIO, I_TX, I_RX, BITRATE = 3.0, 17.4e-3, 18.8e-3, 250e3
E_TX_B = V_RADIO * I_TX * 8 / BITRATE        # J per transmitted byte
E_RX_B = V_RADIO * I_RX * 8 / BITRATE        # J per received byte
PHY, MAC_HDR, FCS = 6, 9, 2                  # bytes (preamble+SFD+len, MAC header, CRC)
ACK_BYTES = PHY + 5                          # 802.15.4 ACK frame
PAYLOAD = {"default": 6, "DBP": 8}           # node id(2) + seq(2) + reading(2) [+ slope(2)]
E_CYCLE = 330e-6 * 2.2 / 1e6                 # J per MSP430 cycle
CYCLES_PER_MAC = 20                          # assumption (int8 x int8 with HW multiplier + loads)
P_MIN = 0.1
TEST_DAYS = 12.0


def frame_bytes(method):
    return PHY + MAC_HDR + FCS + PAYLOAD["DBP" if method == "DBP" else "default"]


def routing(motes):
    c = pd.read_csv(ROOT / "data" / "raw" / "connectivity.txt", sep=r"\s+", header=None,
                    names=["s", "r", "p"]).dropna()
    p = {(int(a), int(b)): float(q) for a, b, q in c.itertuples(index=False) if a != b}
    G = nx.Graph()
    G.add_nodes_from(range(1, 55))
    for i in range(1, 55):
        for j in range(i + 1, 55):
            pf, pr = p.get((i, j), 0.0), p.get((j, i), 0.0)
            if pf >= P_MIN and pr >= P_MIN:
                G.add_edge(i, j, etx=1.0 / (pf * pr))
    best = None
    for g in G.nodes:
        d = nx.single_source_dijkstra_path_length(G, g, weight="etx")
        if all(m in d for m in motes):
            s = sum(d[m] for m in motes)
            if best is None or s < best[0]:
                best = (s, g)
    gw = best[1]
    paths = nx.single_source_dijkstra_path(G, gw, weight="etx")
    parent = {m: paths[m][-2] for m in motes if m != gw}
    return G, gw, paths, parent


def per_packet_costs(G, paths, motes, method):
    """Return dict node -> energy (J) spent network-wide per packet originated at
    `src`, as {src: {node: joules}}."""
    fb = frame_bytes(method)
    out = {}
    for src in motes:
        path = paths[src][::-1]          # src ... gateway
        cost = {}
        for a, b in zip(path[:-1], path[1:]):
            etx = G[a][b]["etx"]
            cost[a] = cost.get(a, 0.0) + etx * (fb * E_TX_B + ACK_BYTES * E_RX_B)
            cost[b] = cost.get(b, 0.0) + etx * (fb * E_RX_B + ACK_BYTES * E_TX_B)
        out[src] = cost
    return out


def energy_table(per_mote, cycles_per_mac=CYCLES_PER_MAC):
    split = json.loads((PROC / "split.json").read_text())
    motes = split["motes"]
    G, gw, paths, parent = routing(motes)
    cost_model = pd.read_csv(RES / "model_cost.csv")
    macs = cost_model.drop_duplicates(["var", "eps", "method"]).set_index(["var", "eps", "method"])["macs"]
    pkt = {m: per_packet_costs(G, paths, motes, m) for m in ["default", "DBP"]}
    rows = []
    for (var, eps, method, seed), g in per_mote.groupby(["var", "eps", "method", "seed"]):
        pc = pkt["DBP" if method == "DBP" else "default"]
        node_e = {m: 0.0 for m in motes}
        for r in g.itertuples(index=False):
            for node, e in pc[r.mote].items():
                if node != gw:
                    node_e[node] = node_e.get(node, 0.0) + e * r.tx
            if r.mote != gw:
                mac = macs.get((var, eps, method), 0)
                node_e[r.mote] += r.npred * mac * cycles_per_mac * E_CYCLE
        vals = np.array([v for k, v in node_e.items() if k != gw]) / TEST_DAYS
        rows.append(dict(var=var, eps=eps, method=method, seed=seed,
                         total_J_day=vals.sum(), mean_J_day=vals.mean(), max_J_day=vals.max()))
    # periodic reporting reference (every valid sample transmitted, no prediction)
    for (var, eps), g in per_mote[per_mote.method == "Last-Value"].groupby(["var", "eps"]):
        pc = pkt["default"]
        node_e = {m: 0.0 for m in motes}
        for r in g.itertuples(index=False):
            for node, e in pc[r.mote].items():
                if node != gw:
                    node_e[node] += e * r.n
        vals = np.array([v for k, v in node_e.items() if k != gw]) / TEST_DAYS
        rows.append(dict(var=var, eps=eps, method="Periodic", seed=0,
                         total_J_day=vals.sum(), mean_J_day=vals.mean(), max_J_day=vals.max()))
    return pd.DataFrame(rows), dict(gateway=gw, parent=parent, n_edges=G.number_of_edges(),
                                    hops={m: len(paths[m]) - 1 for m in motes})


if __name__ == "__main__":
    pm = pd.read_csv(RES / "per_mote.csv")
    t, info = energy_table(pm)
    t.to_csv(RES / "energy.csv", index=False)
    for c in [10, 50]:
        tt, _ = energy_table(pm, c)
        tt.to_csv(RES / f"energy_cpm{c}.csv", index=False)
    (RES / "routing.json").write_text(json.dumps({k: (v if k != "parent" else {str(a): b for a, b in v.items()})
                                                  for k, v in info.items()}, indent=1, default=int))
    print(info["gateway"], info["n_edges"], np.mean(list(info["hops"].values())), max(info["hops"].values()))
    print(t.groupby(["var", "eps", "method"])[["total_J_day", "max_J_day"]].mean().round(3).to_string())
