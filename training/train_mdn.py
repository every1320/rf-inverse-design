"""Train the conditional generative inverse model (mixture density network) for one topology.

input  : target spec features (matching) or target S-parameter curves (filters)
output : a K-component Gaussian mixture over the design vector (in logit space of the unit box)

The trained weights are exported to models/<topology>.npz and run with plain numpy (rfinv/mdn.py),
so the dashboard does not need PyTorch.
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfinv import topologies as T, data as D

K, H, LAYERS = 8, 256, 3
EPS = 1e-4


class MDN(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        layers, w = [], c
        for _ in range(LAYERS):
            layers += [nn.Linear(w, H), nn.SiLU()]
            w = H
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(H, K * (1 + 2 * d))
        self.d = d

    def forward(self, x):
        o = self.head(self.body(x))
        logit_w = o[:, :K]
        mu = o[:, K : K + K * self.d].view(-1, K, self.d)
        log_s = o[:, K + K * self.d :].view(-1, K, self.d).clamp(-7, 2)
        return logit_w, mu, log_s


def nll(model, x, z):
    lw, mu, ls = model(x)
    lp = -0.5 * (((z[:, None, :] - mu) / ls.exp()) ** 2) - ls - 0.5 * np.log(2 * np.pi)
    return -(torch.logsumexp(torch.log_softmax(lw, 1) + lp.sum(2), 1)).mean()


def main(name, epochs=60, seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    top = T.TOPOLOGIES[name]
    d = dict(np.load(ROOT / f"data/{name}_train.npz"))
    c, u = (D.match_rows if top.kind == "match" else D.filter_rows)(d)
    z = np.log(np.clip(u, EPS, 1 - EPS) / (1 - np.clip(u, EPS, 1 - EPS))).astype(np.float32)
    mean, std = c.mean(0), c.std(0) + 1e-6
    x = ((c - mean) / std).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    nv = len(x) // 20
    xv, zv = torch.tensor(x[idx[:nv]]), torch.tensor(z[idx[:nv]])
    xt, zt = torch.tensor(x[idx[nv:]]), torch.tensor(z[idx[nv:]])
    model = MDN(x.shape[1], top.d)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    bs = 2048
    steps = epochs * (len(xt) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.05)
    hist, t0, best, best_state = [], time.time(), 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(len(xt) // bs):
            b = perm[i * bs : (i + 1) * bs]
            loss = nll(model, xt[b], zt[b])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            v = float(nll(model, xv, zv))
        hist.append(dict(epoch=ep + 1, train_nll=tot / (len(xt) // bs), val_nll=v))
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"{name} ep {ep + 1:3d} train {hist[-1]['train_nll']:.3f} val {v:.3f} ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    W = {}
    lin = [m for m in model.modules() if isinstance(m, nn.Linear)]
    for i, m in enumerate(lin):
        W[f"W{i}"] = m.weight.detach().numpy().T.copy()
        W[f"b{i}"] = m.bias.detach().numpy().copy()
    (ROOT / "models").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / f"models/{name}.npz", x_mean=mean, x_std=std, K=K, d=top.d, n_layers=len(lin), **W)
    json.dump(dict(topology=name, rows=len(x), K=K, hidden=H, layers=LAYERS, epochs=epochs, best_val_nll=best,
                   train_seconds=time.time() - t0, history=hist),
              open(ROOT / f"models/{name}_train_log.json", "w"), indent=1)
    print(f"{name}: done, best val NLL {best:.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 60)
