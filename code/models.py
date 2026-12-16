"""Models for the controlled comparison: dense graph attention networks (classifier and
GDN-style forecaster), plus thin wrappers so that every model exposes fit / score."""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score

torch.set_num_threads(2)


# ----------------------------------------------------------------------------- GAT layer
class DenseGAT(nn.Module):
    """Graph attention layer on a dense adjacency (N x N, self loops added), multi-head concat."""

    def __init__(self, in_dim, out_dim, heads=2, dropout=0.1):
        super().__init__()
        self.heads, self.out_dim = heads, out_dim
        self.W = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, out_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, adj):
        B, N, _ = h.shape
        Wh = self.W(h).view(B, N, self.heads, self.out_dim)                  # [B,N,H,D]
        e = (Wh * self.a_src).sum(-1).unsqueeze(2) + (Wh * self.a_dst).sum(-1).unsqueeze(1)  # [B,N,N,H]
        e = F.leaky_relu(e, 0.2)
        mask = (adj > 0).unsqueeze(0).unsqueeze(-1)
        e = e.masked_fill(~mask, float("-inf"))
        alpha = self.drop(torch.softmax(e, dim=2))
        out = torch.einsum("bijh,bjhd->bihd", alpha, Wh).reshape(B, N, self.heads * self.out_dim)
        return F.elu(out), alpha


class GNNClassifier(nn.Module):
    """Sensor-graph classifier with multiple-instance pooling: every sensor node gets a logit,
    the window logit is a soft maximum over nodes, so node logits localise the alarm."""

    def __init__(self, n_nodes, in_dim, adj, hidden=32, heads=2, layers=2, tau=5.0):
        super().__init__()
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32) + torch.eye(n_nodes))
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, hidden) * 0.1)
        self.gats = nn.ModuleList([DenseGAT(hidden, hidden // heads, heads) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.node_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.tau = tau

    def forward(self, x):
        h = self.enc(x) + self.node_emb
        for gat, ln in zip(self.gats, self.norms):
            m, _ = gat(h, self.adj)
            h = ln(h + m)
        node_logit = self.node_head(h).squeeze(-1)                                   # [B,N]
        graph_logit = torch.logsumexp(self.tau * node_logit, dim=1) / self.tau - math.log(node_logit.shape[1]) / self.tau
        return graph_logit, node_logit


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def train_classifier(model, Xtr, ytr, Xva, yva, epochs=60, lr=2e-3, batch=64, patience=10, seed=0, verbose=False):
    """Weighted BCE, Adam, early stopping on validation AUC-PR. Returns best model + history."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr_t = torch.as_tensor(Xtr); ytr_t = torch.as_tensor(ytr, dtype=torch.float32)
    Xva_t = torch.as_tensor(Xva)
    pos_w = torch.tensor(min(20.0, max(1.0, (ytr == 0).sum() / max((ytr == 1).sum(), 1))))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad, hist = -1, None, 0, []
    n = len(Xtr_t)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logit, _ = model(Xtr_t[idx])
            loss = F.binary_cross_entropy_with_logits(logit, ytr_t[idx], pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            sva = model(Xva_t)[0].numpy()
        ap = average_precision_score(yva, sva) if (yva == 1).any() else 0.0
        hist.append(float(ap))
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose:
            print(f"  ep {ep} loss {loss.item():.3f} val AP {ap:.3f}")
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


@torch.no_grad()
def score_classifier(model, X, batch=512):
    model.eval()
    out, nodes = [], []
    Xt = torch.as_tensor(X)
    for i in range(0, len(Xt), batch):
        g, nl = model(Xt[i:i + batch])
        out.append(g.numpy()); nodes.append(nl.numpy())
    return np.concatenate(out), np.concatenate(nodes)


# ---------------------------------------------------------------- GDN-style forecaster
class GNNForecaster(nn.Module):
    """Predict the next 5-s bin value of every sensor from the previous W bins of its graph
    neighbourhood (a GDN-style detector with a fixed correlation graph and learned sensor
    embeddings). Anomaly score = max over sensors of the normalised forecast error."""

    def __init__(self, n_nodes, adj, W=12, hidden=32):
        super().__init__()
        self.register_buffer("adj", torch.as_tensor(adj, dtype=torch.float32) + torch.eye(n_nodes))
        self.node_emb = nn.Parameter(torch.randn(n_nodes, hidden) * 0.1)
        self.enc = nn.Linear(W, hidden)
        self.gat = DenseGAT(hidden, hidden, heads=1, dropout=0.0)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):                      # x [B,N,W]
        h = F.relu(self.enc(x)) + self.node_emb
        m, _ = self.gat(h, self.adj)
        h = h + m
        return self.out(h).squeeze(-1)         # [B,N]


def make_forecast_samples(bins, W=12):
    """bins [T,N] -> X [T-W, N, W], Y [T-W, N]."""
    T, N = bins.shape
    idx = np.arange(W)[None, :] + np.arange(T - W)[:, None]
    X = bins[idx].transpose(0, 2, 1)           # [T-W, N, W]
    Y = bins[W:]
    return X.astype(np.float32), Y.astype(np.float32)


def train_forecaster(model, X, Y, epochs=3, lr=1e-3, batch=256, seed=0, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(Xt)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); tot = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.mse_loss(model(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if verbose:
            print(f"  forecaster ep {ep} mse {tot/n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def forecast_errors(model, X, Y, batch=1024):
    model.eval()
    errs = []
    Xt = torch.as_tensor(X)
    for i in range(0, len(Xt), batch):
        errs.append(np.abs(model(Xt[i:i + batch]).numpy() - Y[i:i + batch]))
    return np.concatenate(errs)                # [T-W, N]


# ------------------------------------------------------------------- tabular wrappers
def make_hgb(seed=0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced",
                                          early_stopping=False, random_state=seed)


def make_iforest(seed=0):
    return IsolationForest(n_estimators=300, max_samples=4096, contamination="auto", random_state=seed, n_jobs=2)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t


# ============================================================================ v0.5 baselines
# Few-label deep anomaly detectors on the tabular window features (same table, same split, same threshold rule
# as the other supervised models), and three zero-label references trained on normal data only.

class _MLP(nn.Module):
    def __init__(self, dims, bias=True, act=nn.ReLU, last_act=False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=bias))
            if i < len(dims) - 2 or last_act:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _balanced_batches(y, batch, n_batches, rng):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    for _ in range(n_batches):
        h = batch // 2
        yield np.concatenate([rng.choice(pos, h, replace=True), rng.choice(neg, batch - h, replace=len(neg) < batch - h)])


def train_devnet(Xtr, ytr, seed=0, epochs=50, n_batches=20, batch=512, margin=5.0, lr=1e-3):
    """DevNet (Pang, Shen and van den Hengel, KDD 2019): a scoring network trained with the deviation loss against a
    Gaussian reference score distribution, from a few labelled anomalies and normal/unlabelled data (balanced batches)."""
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = _MLP([Xtr.shape[1], 20, 1])
    opt = torch.optim.RMSprop(net.parameters(), lr=lr, weight_decay=1e-4)
    X = torch.as_tensor(Xtr, dtype=torch.float32); y = torch.as_tensor(ytr, dtype=torch.float32)
    for ep in range(epochs):
        net.train()
        for b in _balanced_batches(ytr, batch, n_batches, rng):
            ref = torch.randn(5000)
            dev = (net(X[b]).squeeze(-1) - ref.mean()) / ref.std()
            loss = ((1 - y[b]) * dev.abs() + y[b] * F.relu(margin - dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def train_deepsad(Xtr, ytr, seed=0, epochs=50, batch=128, eta=1.0, lr=1e-3, rep=32):
    """Deep SAD (Ruff et al., ICLR 2020) without autoencoder pre-training: a bias-free encoder maps normal and
    unlabelled windows close to a centre c and labelled anomalies away from it (inverse distance)."""
    torch.manual_seed(seed); np.random.seed(seed)
    net = _MLP([Xtr.shape[1], 64, rep], bias=False, act=lambda: nn.LeakyReLU(0.1))
    X = torch.as_tensor(Xtr, dtype=torch.float32); y = torch.as_tensor(ytr, dtype=torch.float32)
    with torch.no_grad():
        c = net(X[y == 0]).mean(0)
        c[(c.abs() < 0.1) & (c < 0)] = -0.1; c[(c.abs() < 0.1) & (c >= 0)] = 0.1
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-6)
    n = len(X)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            d = ((net(X[b]) - c) ** 2).sum(1)
            loss = torch.where(y[b] == 1, eta * (d + 1e-6) ** -1, d).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); net.center = c
    return net


@torch.no_grad()
def score_devnet(net, X):
    return net(torch.as_tensor(X, dtype=torch.float32)).squeeze(-1).numpy()


@torch.no_grad()
def score_deepsad(net, X):
    return ((net(torch.as_tensor(X, dtype=torch.float32)) - net.center) ** 2).sum(1).numpy()


class PCASPE:
    """Classical multivariate statistical process monitoring: PCA fitted on normal windows, keeping the components
    that explain 95 % of the variance; the anomaly score is the squared prediction error (Q statistic)."""

    def __init__(self, var=0.95):
        self.var = var

    def fit(self, X):
        from sklearn.decomposition import PCA
        self.pca = PCA(n_components=self.var, svd_solver="full").fit(X)
        return self

    def score(self, X):
        R = X - self.pca.inverse_transform(self.pca.transform(X))
        return (R ** 2).sum(1)


class USAD(nn.Module):
    """USAD (Audibert et al., KDD 2020): one encoder, two decoders trained adversarially on normal windows (the
    window's bin means of every point, flattened). Score = a*|W-AE1(W)|^2 + b*|W-AE2(AE1(W))|^2, a = b = 0.5."""

    def __init__(self, d, z=None):
        super().__init__()
        z = z or max(8, d // 16)
        self.enc = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, d // 4), nn.ReLU(), nn.Linear(d // 4, z), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Linear(z, d // 4), nn.ReLU(), nn.Linear(d // 4, d // 2), nn.ReLU(), nn.Linear(d // 2, d))
        self.dec2 = nn.Sequential(nn.Linear(z, d // 4), nn.ReLU(), nn.Linear(d // 4, d // 2), nn.ReLU(), nn.Linear(d // 2, d))

    def score(self, X, batch=1024, a=0.5, b=0.5):
        out = []
        with torch.no_grad():
            Xt = torch.as_tensor(X, dtype=torch.float32)
            for i in range(0, len(Xt), batch):
                w = Xt[i:i + batch]; w1 = self.dec1(self.enc(w)); w3 = self.dec2(self.enc(w1))
                out.append((a * ((w - w1) ** 2).mean(1) + b * ((w - w3) ** 2).mean(1)).numpy())
        return np.concatenate(out)


def train_usad(X, seed=0, epochs=30, batch=256, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    m = USAD(X.shape[1])
    o1 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec1.parameters()), lr=lr)
    o2 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec2.parameters()), lr=lr)
    Xt = torch.as_tensor(X, dtype=torch.float32); n = len(Xt)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            w = Xt[perm[i:i + batch]]
            z = m.enc(w); w1 = m.dec1(z); w2 = m.dec2(z); w3 = m.dec2(m.enc(w1))
            l1 = (1 / ep) * ((w - w1) ** 2).mean() + (1 - 1 / ep) * ((w - w3) ** 2).mean()
            o1.zero_grad(); l1.backward(); o1.step()
            z = m.enc(w); w1 = m.dec1(z); w2 = m.dec2(z); w3 = m.dec2(m.enc(w1))
            l2 = (1 / ep) * ((w - w2) ** 2).mean() - (1 - 1 / ep) * ((w - w3) ** 2).mean()
            o2.zero_grad(); l2.backward(); o2.step()
    m.eval()
    return m


class GDN(nn.Module):
    """Graph Deviation Network (Deng and Hooi, AAAI 2021), re-implemented densely: learned sensor embeddings, a graph
    of the top-k most similar embeddings (cosine), embedding-aware graph attention over the previous W bins of each
    sensor, and an output layer on the element-wise product of the aggregated representation and the embedding.
    Forecasts the next bin of every sensor; the anomaly score is the maximum over sensors of the robustly normalised
    forecast error (median / inter-quartile range on normal data), smoothed over three bins."""

    def __init__(self, n_nodes, W=12, dim=64, topk=15, hidden=64):
        super().__init__()
        self.N, self.topk = n_nodes, min(topk, n_nodes - 1)
        self.emb = nn.Parameter(torch.empty(n_nodes, dim)); nn.init.kaiming_uniform_(self.emb, a=math.sqrt(5))
        self.lin = nn.Linear(W, dim, bias=False)
        self.att_i = nn.Parameter(torch.empty(1, 2 * dim)); self.att_j = nn.Parameter(torch.empty(1, 2 * dim))
        nn.init.xavier_uniform_(self.att_i); nn.init.xavier_uniform_(self.att_j)
        self.bn = nn.BatchNorm1d(dim)
        self.out = nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def graph(self):
        e = F.normalize(self.emb.detach(), dim=1)
        sim = e @ e.T
        idx = sim.topk(self.topk + 1, dim=1).indices                     # neighbours incl. self
        A = torch.zeros(self.N, self.N); A.scatter_(1, idx, 1.0)
        return A

    def forward(self, x):                                                # x [B, N, W]
        B = x.shape[0]
        h = self.lin(x)                                                  # [B, N, D]
        g = torch.cat([h, self.emb.unsqueeze(0).expand(B, -1, -1)], -1)  # [B, N, 2D]
        ei = (g * self.att_i).sum(-1).unsqueeze(2); ej = (g * self.att_j).sum(-1).unsqueeze(1)
        e = F.leaky_relu(ei + ej, 0.2)
        A = self.graph().to(x.device)
        e = e.masked_fill(A.unsqueeze(0) == 0, float("-inf"))
        alpha = torch.softmax(e, dim=2)
        z = torch.einsum("bij,bjd->bid", alpha, h)                       # [B, N, D]
        z = F.relu(self.bn(z.reshape(B * self.N, -1))).reshape(B, self.N, -1)
        o = (z * self.emb.unsqueeze(0)).reshape(B * self.N, -1)
        return self.out(o).reshape(B, self.N)
