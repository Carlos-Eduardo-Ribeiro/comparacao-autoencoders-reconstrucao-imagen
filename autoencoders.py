"""Comparação de arquiteturas de Autoencoders no Fashion-MNIST.

Modelos: AE, DAE, SAE, CAE, VAE (+ baseline PCA).
Métricas: MSE, MAE, SSIM, dim. latente, nº de parâmetros, tempo de inferência,
          (extra) acurácia de linear probe no espaço latente e robustez a ruído.

Uso:
    python autoencoders.py --data ../fashion_data --out results --epochs 15 --seeds 0 1 2
    python autoencoders.py --data ../fashion_data --out results --sweep   # varredura de dim. latente
"""
import argparse, gzip, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(2)
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
           "Shirt", "Sneaker", "Bag", "Ankle boot"]


# ----------------------------------------------------------------- dados
def load_idx(path, labels=False):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    if labels:
        return np.frombuffer(buf, np.uint8, offset=8).astype(np.int64)
    return np.frombuffer(buf, np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255.0


def load_data(root, seed=0):
    xtr = load_idx(f"{root}/train-images-idx3-ubyte.gz")
    ytr = load_idx(f"{root}/train-labels-idx1-ubyte.gz", True)
    xte = load_idx(f"{root}/t10k-images-idx3-ubyte.gz")
    yte = load_idx(f"{root}/t10k-labels-idx1-ubyte.gz", True)
    # divisão fixa treino/validação (54k/6k), independente da semente de treino
    rng = np.random.RandomState(123)
    idx = rng.permutation(len(xtr))
    va, tr = idx[:6000], idx[6000:]
    t = lambda a: torch.from_numpy(a).unsqueeze(1)
    return (t(xtr[tr]), torch.from_numpy(ytr[tr]), t(xtr[va]), torch.from_numpy(ytr[va]),
            t(xte), torch.from_numpy(yte))


# --------------------------------------------------------------- modelos
class AE(nn.Module):
    """Autoencoder tradicional (MLP): 784-256-128-d-128-256-784."""
    kind = "AE"

    def __init__(self, d=32, latent_relu=False):
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, d))
        self.latent_act = nn.ReLU() if latent_relu else nn.Identity()
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(),
                                 nn.Linear(256, 784), nn.Sigmoid())

    def encode(self, x):
        return self.latent_act(self.enc(x))

    def decode(self, z):
        return self.dec(z).view(-1, 1, 28, 28)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class DAE(AE):
    """Denoising AE: mesma arquitetura do AE; ruído gaussiano só no treino."""
    kind = "DAE"


class SAE(AE):
    """Sparse AE: ativação ReLU no código + penalidade L1 sobre o código."""
    kind = "SAE"

    def __init__(self, d=32):
        super().__init__(d, latent_relu=True)


class CAE(nn.Module):
    """Autoencoder convolucional com gargalo denso de dimensão d."""
    kind = "CAE"

    def __init__(self, d=32):
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(),     # 14x14
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),    # 7x7
            nn.Flatten(), nn.Linear(32 * 7 * 7, d))
        self.fc = nn.Sequential(nn.Linear(d, 32 * 7 * 7), nn.ReLU())
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, 2, 1, output_padding=1), nn.ReLU(),  # 14x14
            nn.ConvTranspose2d(16, 1, 3, 2, 1, output_padding=1), nn.Sigmoid())  # 28x28

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 32, 7, 7))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class VAE(nn.Module):
    """VAE (MLP): codificador gera (mu, logvar); na avaliação usa-se z = mu."""
    kind = "VAE"

    def __init__(self, d=32):
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.mu = nn.Linear(128, d)
        self.logvar = nn.Linear(128, d)
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(),
                                 nn.Linear(256, 784), nn.Sigmoid())

    def encode(self, x):               # representação determinística = média
        return self.mu(self.enc(x))

    def decode(self, z):
        return self.dec(z).view(-1, 1, 28, 28)

    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        return self.decode(z), (mu, lv)


MODELS = {"AE": AE, "DAE": DAE, "SAE": SAE, "CAE": CAE, "VAE": VAE}
HP = dict(noise_std=0.3, sae_l1=1e-3, vae_beta=1.0, lr=1e-3, bs=128)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------- treino
def loss_fn(model, x):
    kind = model.kind
    if kind == "DAE":
        xin = (x + HP["noise_std"] * torch.randn_like(x)).clamp(0, 1)
        xr, _ = model(xin)
        return F.mse_loss(xr, x)
    if kind == "SAE":
        xr, z = model(x)
        return F.mse_loss(xr, x) + HP["sae_l1"] * z.abs().mean()
    if kind == "VAE":
        xr, (mu, lv) = model(x)
        rec = F.binary_cross_entropy(xr, x, reduction="sum") / x.size(0)
        kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / x.size(0)
        return (rec + HP["vae_beta"] * kl) / 784.0   # normalizado por pixel
    xr, _ = model(x)
    return F.mse_loss(xr, x)


@torch.no_grad()
def val_loss(model, xva):
    model.eval()
    return float(np.mean([loss_fn(model, xva[i:i + 1000]).item() for i in range(0, len(xva), 1000)]))


def train(model, xtr, xva, epochs, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"])
    best, best_state, hist = 1e9, None, []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), HP["bs"]):
            x = xtr[perm[i:i + HP["bs"]]]
            opt.zero_grad()
            l = loss_fn(model, x)
            l.backward()
            opt.step()
            tot += l.item() * len(x)
        vl = val_loss(model, xva)
        hist.append((ep + 1, tot / len(xtr), vl))
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    return train_time, hist


# ------------------------------------------------------------- avaliação
@torch.no_grad()
def reconstruct(model, x, bs=1000):
    model.eval()
    return torch.cat([model(x[i:i + bs])[0] for i in range(0, len(x), bs)])


@torch.no_grad()
def encode_all(model, x, bs=1000):
    model.eval()
    return torch.cat([model.encode(x[i:i + bs]) for i in range(0, len(x), bs)])


def recon_metrics(xr, x):
    mse = F.mse_loss(xr, x).item()
    mae = F.l1_loss(xr, x).item()
    a, b = x.squeeze(1).numpy(), xr.squeeze(1).numpy()
    ss = np.mean([ssim_fn(a[i], b[i], data_range=1.0) for i in range(len(a))])
    return mse, mae, float(ss)


@torch.no_grad()
def inference_time(model, x, bs=256, reps=30):
    """Tempo mediano (ms) para reconstruir um lote de 256 imagens, CPU, 2 threads."""
    model.eval()
    xb = x[:bs]
    for _ in range(5):
        model(xb)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        model(xb)
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def linear_probe(ztr, ytr, zte, yte):
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-8
    clf = LogisticRegression(max_iter=300)
    clf.fit((ztr - mu) / sd, ytr)
    return float(clf.score((zte - mu) / sd, yte))


def evaluate(model, data, name_extra=None, probe=True):
    xtr, ytr, xva, yva, xte, yte = data
    xr = reconstruct(model, xte)
    mse, mae, ss = recon_metrics(xr, xte)
    # robustez: entrada ruidosa (σ=0.3), alvo = imagem limpa
    g = torch.Generator().manual_seed(999)
    xn = (xte + 0.3 * torch.randn(xte.shape, generator=g)).clamp(0, 1)
    nmse, _, nss = recon_metrics(reconstruct(model, xn), xte)
    out = dict(MSE=mse, MAE=mae, SSIM=ss, MSE_noisy=nmse, SSIM_noisy=nss,
               params=n_params(model), latent_dim=model.d,
               infer_ms_per_256=inference_time(model, xte))
    if probe:
        ztr = encode_all(model, xtr[:20000]).numpy()
        zte = encode_all(model, xte).numpy()
        out["probe_acc"] = linear_probe(ztr, ytr[:20000].numpy(), zte, yte.numpy())
    if model.kind == "SAE":
        z = encode_all(model, xte)
        out["active_frac"] = float((z > 1e-3).float().mean())
    return out


def pca_baseline(data, d):
    xtr, ytr, _, _, xte, yte = data
    A = xtr.view(len(xtr), -1).numpy()
    pca = PCA(n_components=d, random_state=0).fit(A)
    zte = pca.transform(xte.view(len(xte), -1).numpy())
    xr = torch.from_numpy(pca.inverse_transform(zte).astype(np.float32)).clamp(0, 1).view(-1, 1, 28, 28)
    mse, mae, ss = recon_metrics(xr, xte)
    ztr = pca.transform(A[:20000])
    acc = linear_probe(ztr, ytr[:20000].numpy(), zte, yte.numpy())
    params = pca.components_.size + pca.mean_.size
    return dict(model="PCA", MSE=mse, MAE=mae, SSIM=ss, latent_dim=d, params=int(params), probe_acc=acc), pca


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../fashion_data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--sweep", action="store_true", help="varre d em {8,16,32,64} (1 semente)")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load_data(a.data)
    xte = data[4]
    dims = [8, 16, 32, 64] if a.sweep else [a.d]
    seeds = [0] if a.sweep else a.seeds
    rows, hists = [], {}
    for d in dims:
        if a.sweep or d == a.d:
            r, _ = pca_baseline(data, d)
            r.update(seed=-1, epochs=0)
            rows.append(r)
            print("PCA", d, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        for name in a.models:
            for s in seeds:
                torch.manual_seed(s)
                m = MODELS[name](d)
                tt, hist = train(m, data[0], data[2], a.epochs, s)
                r = evaluate(m, data)
                r.update(model=name, seed=s, train_s=tt, epochs=a.epochs)
                rows.append(r)
                hists[f"{name}_d{d}_s{s}"] = hist
                print(name, f"d={d} seed={s}", {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
                if not a.sweep and s == seeds[0]:
                    torch.save(m.state_dict(), f"{a.out}/{name}_d{d}_s{s}.pt")
                pd.DataFrame(rows).to_csv(f"{a.out}/{'sweep' if a.sweep else 'main'}_runs.csv", index=False)
    json.dump(hists, open(f"{a.out}/{'sweep' if a.sweep else 'main'}_history.json", "w"))
    json.dump(HP, open(f"{a.out}/hyperparams.json", "w"))


if __name__ == "__main__":
    main()
