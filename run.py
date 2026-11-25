"""Orquestrador único do projeto (mantém autoencoders.py e analyze.py inalterados).

Uso:
    python run.py                 # pipeline completo: baixa dados, treina, gera figuras, tabelas LaTeX e KL do VAE
    python run.py --only download # apenas baixa o Fashion-MNIST
    python run.py --only post     # apenas pós-processamento (analyze.py, curvas, tabelas LaTeX e KL do VAE)
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import autoencoders as A

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
DATA_FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]
ORDER = ["PCA", "AE", "DAE", "SAE", "CAE", "VAE"]
DIMS = [8, 16, 32, 64]


def download_data(dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    for fname in DATA_FILES:
        path = os.path.join(dest, fname)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        print(f"[download] {fname} -> {path}")
        urllib.request.urlretrieve(f"{BASE_URL}/{fname}", path)


def run_cmd(cmd: list[str], log_path: str | None = None) -> None:
    print("[exec]", " ".join(cmd))
    if log_path is None:
        subprocess.run(cmd, check=True)
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def fix_training_curves(results_dir: str = "results", fig_dir: str = "figures") -> None:
    col = {"AE": "#eb6834", "DAE": "#1baf7a", "SAE": "#eda100", "CAE": "#e87ba4", "VAE": "#008300"}
    ink, grid = "#2b2b29", "#e4e3dd"
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink, "text.color": ink,
        "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": grid, "axes.axisbelow": True, "figure.dpi": 150,
    })
    with open(os.path.join(results_dir, "main_history.json"), "r", encoding="utf-8") as f:
        h = json.load(f)
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for k in ["AE", "DAE", "SAE", "CAE"]:
        e = np.array(h[f"{k}_d32_s0"])
        axs[0].plot(e[:, 0], e[:, 2], lw=2, color=col[k], label=k)
    axs[0].set_title("Modelos com perda MSE (+ L1 no SAE)", fontsize=9)
    axs[0].set_xlabel("Época")
    axs[0].set_ylabel("Perda de validação")
    axs[0].legend(fontsize=7.5, frameon=False)

    e_vae = np.array(h["VAE_d32_s0"])
    axs[1].plot(e_vae[:, 0], e_vae[:, 2], lw=2, color=col["VAE"], label="VAE (BCE + KL / 784)")
    axs[1].set_title("VAE (escala ELBO por pixel)", fontsize=9)
    axs[1].set_xlabel("Época")
    axs[1].set_ylabel("Perda de validação")
    axs[1].legend(fontsize=7.5, frameon=False)

    fig.suptitle("Curvas de validação no experimento principal (d = 32, semente 0)", fontsize=9.5)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, "fig_training_curves.png"), bbox_inches="tight")
    plt.close(fig)


def generate_latex_tables(results_dir: str = "results", out_dir: str = "article/tables") -> None:
    os.makedirs(out_dir, exist_ok=True)
    tm = pd.read_csv(os.path.join(results_dir, "table_main.csv"))
    tr = pd.read_csv(os.path.join(results_dir, "table_robust.csv")).set_index("Modelo")
    sw = pd.read_csv(os.path.join(results_dir, "sweep_runs.csv"))

    pt_num = lambda v: "---" if str(v) == "—" else str(v).replace(".", ",").replace("±", r"$\pm$")
    pt_int = lambda v: f"{int(v):,}".replace(",", ".")
    pmean = lambda v: float(str(v).split("±")[0].strip())
    bold_if = lambda raw, cond: rf"\textbf{{{pt_num(raw)}}}" if cond else pt_num(raw)

    # Tabela 1
    b_mse = min(pmean(v) for v in tm["MSE"])
    b_mae = min(pmean(v) for v in tm["MAE"])
    b_ssim = max(pmean(v) for v in tm["SSIM"])
    t1 = [
        r"\begin{table}[htbp]", r"  \centering",
        r"  \caption{Reconstrução no conjunto de teste ($d = 32$) e custo computacional. Média $\pm$ desvio padrão em 3 sementes; a PCA é determinística (tempos não medidos indicados por ``---'').}",
        r"  \label{tab:main}", r"  \footnotesize", r"  \begin{tabular}{lcccccc}", r"    \toprule",
        r"    \textbf{Modelo} & \textbf{MSE ($\downarrow$)} & \textbf{MAE ($\downarrow$)} & \textbf{SSIM ($\uparrow$)} & \textbf{Parâmetros} & \textbf{Infer. (ms/256 img)} & \textbf{Treino (s)} \\",
        r"    \midrule",
    ]
    for _, r in tm.iterrows():
        t1.append(
            f"    {str(r['Modelo']):<3s} & "
            f"{bold_if(r['MSE'], abs(pmean(r['MSE']) - b_mse) < 1e-9)} & "
            f"{bold_if(r['MAE'], abs(pmean(r['MAE']) - b_mae) < 1e-9)} & "
            f"{bold_if(r['SSIM'], abs(pmean(r['SSIM']) - b_ssim) < 1e-9)} & "
            f"{pt_int(r['Parâmetros'])} & {pt_num(r['Inferência (ms/256 img)'])} & {pt_num(r['Treino (s)'])} \\\\"
        )
    t1 += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    open(os.path.join(out_dir, "table_main.tex"), "w", encoding="utf-8").write("\n".join(t1))

    # Tabela 2
    b_pr = max(pmean(v) for v in tm["Probe linear (acc)"])
    b_nmse = min(pmean(v) for v in tr["MSE ruidoso"])
    b_nssim = max(pmean(v) for v in tr["SSIM ruidoso"])
    t2 = [
        r"\begin{table}[htbp]", r"  \centering",
        r"  \caption{Acurácia do \textit{probe linear} sobre o código ($d = 32$) e reconstrução a partir de entrada com ruído gaussiano $\sigma = 0{,}3$ (alvo: imagem limpa). Métricas ruidosas da PCA não foram calculadas no protocolo original.}",
        r"  \label{tab:robust}", r"  \footnotesize", r"  \begin{tabular}{lccc}", r"    \toprule",
        r"    \textbf{Modelo} & \textbf{Probe linear: acurácia ($\uparrow$)} & \textbf{MSE com entrada ruidosa ($\downarrow$)} & \textbf{SSIM com entrada ruidosa ($\uparrow$)} \\",
        r"    \midrule",
    ]
    for _, r in tm.iterrows():
        m = str(r["Modelo"])
        pr_s = bold_if(r["Probe linear (acc)"], abs(pmean(r["Probe linear (acc)"]) - b_pr) < 1e-9)
        if m in tr.index:
            nmse_s = bold_if(tr.loc[m, "MSE ruidoso"], abs(pmean(tr.loc[m, "MSE ruidoso"]) - b_nmse) < 1e-9)
            nssim_s = bold_if(tr.loc[m, "SSIM ruidoso"], abs(pmean(tr.loc[m, "SSIM ruidoso"]) - b_nssim) < 1e-9)
        else:
            nmse_s, nssim_s = "---", "---"
        t2.append(f"    {m:<3s} & {pr_s} & {nmse_s} & {nssim_s} \\\\")
    t2 += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    open(os.path.join(out_dir, "table_robust.tex"), "w", encoding="utf-8").write("\n".join(t2))

    # Tabela 3
    sp = sw.pivot(index="model", columns="latent_dim", values="SSIM").reindex(ORDER)
    pp = sw.pivot(index="model", columns="latent_dim", values="probe_acc").reindex(ORDER)
    t3 = [
        r"\begin{table}[htbp]", r"  \centering",
        r"  \caption{SSIM por dimensão latente e acurácia do \textit{probe linear} em $d = 8$ e $d = 64$ (1 semente, 20 épocas).}",
        r"  \label{tab:sweep}", r"  \footnotesize", r"  \begin{tabular}{lcccccc}", r"    \toprule",
        r"    \textbf{Modelo} & \textbf{SSIM $d=8$} & \textbf{SSIM $d=16$} & \textbf{SSIM $d=32$} & \textbf{SSIM $d=64$} & \textbf{Probe $d=8$} & \textbf{Probe $d=64$} \\",
        r"    \midrule",
    ]
    for m in ORDER:
        cells = []
        for d in DIMS:
            v, b = round(float(sp.loc[m, d]), 3), round(float(sp[d].max()), 3)
            s = f"{v:.3f}".replace(".", ",")
            cells.append(rf"\textbf{{{s}}}" if v == b else s)
        for d in [8, 64]:
            v, b = round(float(pp.loc[m, d]), 3), round(float(pp[d].max()), 3)
            s = f"{v:.3f}".replace(".", ",")
            cells.append(rf"\textbf{{{s}}}" if v == b else s)
        t3.append(f"    {m:<3s} & " + " & ".join(cells) + r" \\")
    t3 += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    open(os.path.join(out_dir, "table_sweep.tex"), "w", encoding="utf-8").write("\n".join(t3))


@torch.no_grad()
def check_vae_kl(data_dir: str, results_dir: str = "results", d: int = 32, thr: float = 0.05) -> None:
    ckpt = os.path.join(results_dir, f"VAE_d{d}_s0.pt")
    if not os.path.exists(ckpt):
        return
    _, _, _, _, xte, _ = A.load_data(data_dir)
    m = A.VAE(d=d)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    kls = []
    for i in range(0, len(xte), 1000):
        h = m.enc(xte[i:i + 1000])
        mu, lv = m.mu(h), m.logvar(h)
        kls.append((-0.5 * (1 + lv - mu.pow(2) - lv.exp())).numpy())
    kl = np.concatenate(kls, 0).mean(0)
    act = kl[kl > thr]
    out = {
        "n_active": int(len(act)), "latent_dim": d, "threshold_nats": thr,
        "active_min_nats": float(act.min()) if len(act) else 0.0,
        "active_max_nats": float(act.max()) if len(act) else 0.0,
        "total_kl_nats": float(kl.sum()),
        "kl_per_dim_nats": [round(float(v), 5) for v in kl],
    }
    with open(os.path.join(results_dir, "vae_kl_diag.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[VAE KL] {out['n_active']}/{d} dims > {thr} nats ({out['active_min_nats']:.2f}–{out['active_max_nats']:.2f} nats)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../fashion_data")
    ap.add_argument("--only", choices=["all", "download", "post"], default="all")
    args = ap.parse_args()

    download_data(args.data)
    if args.only == "download":
        return

    py = sys.executable
    if args.only == "all":
        run_cmd([py, "autoencoders.py", "--data", args.data, "--out", "results", "--epochs", "30", "--seeds", "0", "1", "2"], "results/main.log")
        run_cmd([py, "autoencoders.py", "--data", args.data, "--out", "results", "--epochs", "20", "--sweep"], "results/sweep.log")

    run_cmd([py, "analyze.py"])
    fix_training_curves()
    generate_latex_tables()
    check_vae_kl(args.data)
    print("[ok] Pipeline concluído. Suba article/main.tex, article/references.bib, article/tables/ e figures/ no Overleaf.")


if __name__ == "__main__":
    main()
