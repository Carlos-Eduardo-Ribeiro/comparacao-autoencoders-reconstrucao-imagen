"""Agrega resultados (results/*.csv) e gera tabelas e figuras do artigo."""
import json, os, sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import autoencoders as A

R = "results"
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
COL = {"PCA": "#2a78d6", "AE": "#eb6834", "DAE": "#1baf7a", "SAE": "#eda100", "CAE": "#e87ba4", "VAE": "#008300"}
ORDER = ["PCA", "AE", "DAE", "SAE", "CAE", "VAE"]
INK, GRID = "#2b2b29", "#e4e3dd"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "figure.dpi": 150})

df = pd.read_csv(f"{R}/main_runs.csv")
metrics = ["MSE", "MAE", "SSIM", "MSE_noisy", "SSIM_noisy", "probe_acc", "params", "latent_dim",
           "infer_ms_per_256", "train_s", "active_frac"]
g = df.groupby("model")[[m for m in metrics if m in df]]
mean, std = g.mean().reindex(ORDER), g.std().reindex(ORDER).fillna(0)
mean.to_csv(f"{R}/summary_mean.csv")
std.to_csv(f"{R}/summary_std.csv")

# ---- tabela formatada (markdown) para o artigo
def fmt(m, s, nd):
    return f"{m:.{nd}f} ± {s:.{nd}f}" if s > 0 else f"{m:.{nd}f}"
rows = []
for k in ORDER:
    mm, ss = mean.loc[k], std.loc[k]
    rows.append({"Modelo": k, "MSE": fmt(mm.MSE, ss.MSE, 4), "MAE": fmt(mm.MAE, ss.MAE, 4),
                 "SSIM": fmt(mm.SSIM, ss.SSIM, 3), "Dim. latente": int(mm.latent_dim),
                 "Parâmetros": int(mm.params),
                 "Inferência (ms/256 img)": "—" if k == "PCA" else fmt(mm.infer_ms_per_256, ss.infer_ms_per_256, 2),
                 "Treino (s)": "—" if k == "PCA" else f"{mm.train_s:.0f}",
                 "Probe linear (acc)": fmt(mm.probe_acc, ss.probe_acc, 3)})
pd.DataFrame(rows).to_csv(f"{R}/table_main.csv", index=False)
open(f"{R}/table_main.md", "w").write(pd.DataFrame(rows).to_markdown(index=False))
rob = []
for k in ORDER:
    if k == "PCA":
        continue
    mm, ss = mean.loc[k], std.loc[k]
    rob.append({"Modelo": k, "MSE limpo": fmt(mm.MSE, ss.MSE, 4), "MSE ruidoso": fmt(mm.MSE_noisy, ss.MSE_noisy, 4),
                "SSIM limpo": fmt(mm.SSIM, ss.SSIM, 3), "SSIM ruidoso": fmt(mm.SSIM_noisy, ss.SSIM_noisy, 3)})
pd.DataFrame(rob).to_csv(f"{R}/table_robust.csv", index=False)
open(f"{R}/table_robust.md", "w").write(pd.DataFrame(rob).to_markdown(index=False))

# ---- Fig 1: barras (reconstrução) com rótulos de valor
fig, axs = plt.subplots(1, 3, figsize=(9, 2.9))
for ax, (m, lab, nd) in zip(axs, [("MSE", "MSE (↓)", 4), ("MAE", "MAE (↓)", 4), ("SSIM", "SSIM (↑)", 3)]):
    for i, k in enumerate(ORDER):
        ax.bar(i, mean.loc[k, m], yerr=std.loc[k, m], color=COL[k], width=0.62, capsize=2,
               error_kw=dict(lw=0.8, color=INK))
        ax.text(i, mean.loc[k, m] + std.loc[k, m] + 0.01 * mean[m].max(), f"{mean.loc[k, m]:.{nd}f}",
                ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, fontsize=7.5)
    ax.set_title(lab, fontsize=9)
    ax.set_ylim(0, mean[m].max() * 1.18)
    ax.grid(axis="x", visible=False)
fig.suptitle("Qualidade de reconstrução no conjunto de teste (d = 32; média ± desvio, 3 sementes)", fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_recon_metrics.png")
plt.close(fig)

# ---- Fig 2: custo x qualidade
fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
for k in ORDER[1:]:
    axs[0].scatter(mean.loc[k, "params"] / 1e3, mean.loc[k, "SSIM"], s=55, color=COL[k], edgecolor="white", linewidth=1.2, zorder=3)
    axs[0].annotate(k, (mean.loc[k, "params"] / 1e3, mean.loc[k, "SSIM"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    axs[1].scatter(mean.loc[k, "infer_ms_per_256"], mean.loc[k, "SSIM"], s=55, color=COL[k], edgecolor="white", linewidth=1.2, zorder=3)
    axs[1].annotate(k, (mean.loc[k, "infer_ms_per_256"], mean.loc[k, "SSIM"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
axs[0].set_xlabel("Parâmetros (milhares)")
axs[1].set_xlabel("Tempo de inferência (ms / 256 imagens, CPU)")
for a_ in axs:
    a_.set_ylabel("SSIM (teste)")
fig.tight_layout()
fig.savefig(f"{FIG}/fig_cost_quality.png")
plt.close(fig)

# ---- Fig 3: varredura da dimensão latente
if os.path.exists(f"{R}/sweep_runs.csv"):
    sw = pd.read_csv(f"{R}/sweep_runs.csv")
    sw.to_csv(f"{R}/table_sweep.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 2.9))
    for ax, (m, lab) in zip(axs, [("MSE", "MSE (↓)"), ("SSIM", "SSIM (↑)"), ("probe_acc", "Acurácia do probe linear (↑)")]):
        for k in ORDER:
            s = sw[sw.model == k].sort_values("latent_dim")
            ax.plot(s.latent_dim, s[m], marker="o", ms=4.5, lw=2, color=COL[k], label=k)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64])
        ax.set_xticklabels([8, 16, 32, 64])
        ax.set_xlabel("Dimensão latente d")
        ax.set_title(lab, fontsize=9)
    axs[0].set_yscale("log")
    axs[2].legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_latent_sweep.png")
    plt.close(fig)

# ---- Fig 4: curvas de treino (validação) semente 0
h = json.load(open(f"{R}/main_history.json"))
fig, ax = plt.subplots(figsize=(4.4, 3))
for k in ORDER[1:]:
    e = np.array(h[f"{k}_d32_s0"])
    ax.plot(e[:, 0], e[:, 2], lw=2, color=COL[k], label=k)
ax.set_yscale("log")
ax.set_xlabel("Época")
ax.set_ylabel("Perda de validação (objetivo de cada modelo)")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_training_curves.png")
plt.close(fig)

# ---- Fig 5: grade de reconstruções (semente 0) limpo e ruidoso
data = A.load_data("fashion_data" if os.path.exists("fashion_data") else "../fashion_data")
xte = data[4]
idx = [0, 1, 2, 3, 4, 5, 6, 7]
x = xte[idx]
g_ = torch.Generator().manual_seed(1)
xn = (x + 0.3 * torch.randn(x.shape, generator=g_)).clamp(0, 1)
_, _, _, _, _, _ = data
rec_clean, rec_noisy = {}, {}
for k in ORDER[1:]:
    m = A.MODELS[k](32)
    m.load_state_dict(torch.load(f"{R}/{k}_d32_s0.pt"))
    m.eval()
    with torch.no_grad():
        rec_clean[k] = m(x)[0]
        rec_noisy[k] = m(xn)[0]
# PCA
_, pca = A.pca_baseline(data, 32)
def pca_rec(t):
    z = pca.transform(t.view(len(t), -1).numpy())
    return torch.from_numpy(pca.inverse_transform(z).astype(np.float32)).clamp(0, 1).view(-1, 1, 28, 28)
rec_clean["PCA"], rec_noisy["PCA"] = pca_rec(x), pca_rec(xn)

for tag, inp, rec in [("clean", x, rec_clean), ("noisy", xn, rec_noisy)]:
    rows_ = [("Entrada" if tag == "noisy" else "Original", inp)] + [(k, rec[k]) for k in ORDER]
    fig, axs = plt.subplots(len(rows_), len(idx), figsize=(len(idx) * 0.9, len(rows_) * 0.95))
    for r, (lab, imgs) in enumerate(rows_):
        for c in range(len(idx)):
            axs[r, c].imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=1)
            axs[r, c].axis("off")
        axs[r, 0].text(-0.15, 0.5, lab, transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.995, top=0.995, bottom=0.005, wspace=0.03, hspace=0.03)
    fig.savefig(f"{FIG}/fig_recon_grid_{tag}.png")
    plt.close(fig)

# ---- Fig 6: amostras geradas do VAE vs decodificador AE (z ~ N(0,I))
torch.manual_seed(0)
fig, axs = plt.subplots(2, 8, figsize=(8 * 0.9, 2 * 0.95))
for r, k in enumerate(["VAE", "AE"]):
    m = A.MODELS[k](32)
    m.load_state_dict(torch.load(f"{R}/{k}_d32_s0.pt"))
    m.eval()
    with torch.no_grad():
        z = torch.randn(8, 32)
        if k == "AE":  # escala dos códigos reais
            zz = A.encode_all(m, xte[:5000])
            z = zz.mean(0) + torch.randn(8, 32) * zz.std(0)
        s = m.decode(z)
    for c in range(8):
        axs[r, c].imshow(s[c, 0], cmap="gray", vmin=0, vmax=1)
        axs[r, c].axis("off")
    axs[r, 0].text(-0.15, 0.5, k, transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=8)
fig.subplots_adjust(left=0.08, right=0.995, top=0.995, bottom=0.005, wspace=0.03, hspace=0.03)
fig.savefig(f"{FIG}/fig_generation.png")
plt.close(fig)
print(open(f"{R}/table_main.md").read())
print(open(f"{R}/table_robust.md").read())
