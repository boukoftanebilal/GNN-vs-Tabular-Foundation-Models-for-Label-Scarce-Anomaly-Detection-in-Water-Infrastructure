#!/usr/bin/env bash
# First-generation TabPFN (ICLR 2023 checkpoint) in a separate virtual environment.
# The old package needs four small patches to run on current PyTorch / scikit-learn.
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)
python3 -m venv --system-site-packages "$ROOT/v1env"
"$ROOT/v1env/bin/pip" install --quiet --no-deps tabpfn==0.1.10   # the "yanked version" warning is harmless
# locate the package without importing it (the unpatched package does not import on current PyTorch)
PKG=$("$ROOT/v1env/bin/python" -c "import importlib.util; print(importlib.util.find_spec('tabpfn').submodule_search_locations[0])")
mkdir -p "$PKG/models_diff" "$ROOT/models"
CKPT=prior_diff_real_checkpoint_n_0_epoch_42.cpkt
[ -s "$ROOT/models/$CKPT" ] || curl -L -o "$ROOT/models/$CKPT" \
  "https://raw.githubusercontent.com/PriorLabs/TabPFN/tabpfn_v1/tabpfn/models_diff/$CKPT"
cp "$ROOT/models/$CKPT" "$PKG/models_diff/"
"$ROOT/v1env/bin/python" - "$PKG" <<'EOF'
import pathlib, re, sys
pkg = pathlib.Path(sys.argv[1])
# 1. torch no longer re-exports Tensor / Optional from torch.nn.modules.transformer
p = pkg / "layer.py"; s = p.read_text()
s = s.replace("from torch.nn.modules.transformer import _get_activation_fn, Module, Tensor, Optional, MultiheadAttention, Linear, Dropout, LayerNorm",
              "from torch.nn.modules.transformer import _get_activation_fn, Module, MultiheadAttention, Linear, Dropout, LayerNorm\nfrom torch import Tensor\nfrom typing import Optional")
p.write_text(s)
# 2. torch.load defaults to weights_only=True since torch 2.6
for f in pkg.rglob("*.py"):
    t = f.read_text()
    if "torch.load(" in t and "weights_only" not in t:
        out, i = "", 0
        while True:
            j = t.find("torch.load(", i)
            if j < 0: out += t[i:]; break
            out += t[i:j]; k = j + len("torch.load("); depth = 1
            while depth:
                depth += (t[k] == "(") - (t[k] == ")"); k += 1
            out += f"torch.load({t[j + len('torch.load('):k - 1]}, weights_only=False)"; i = k
        f.write_text(out)
# 3. never try to download (the old URL is gone); just report absence
p = pkg / "scripts" / "transformer_prediction_interface.py"; s = p.read_text()
s = s.replace("        if not Path(model_path).is_file():  # or Path(results_file).is_file():\n            print('We have to download the TabPFN, as there is no checkpoint at ', model_path)",
              "        if not Path(model_path).is_file():\n            return None, None, None\n        if False:\n            print('We have to download the TabPFN, as there is no checkpoint at ', model_path)")
p.write_text(s)
# 4. scikit-learn renamed force_all_finite -> ensure_all_finite
for f in pkg.rglob("*.py"):
    t = f.read_text()
    if "force_all_finite=" in t:
        f.write_text(t.replace("force_all_finite=", "ensure_all_finite="))
print("TabPFN v1 patched at", pkg)
EOF
"$ROOT/v1env/bin/python" -c "
import numpy as np, warnings; warnings.filterwarnings('ignore')
from tabpfn import TabPFNClassifier
X = np.random.randn(300, 20); y = (X[:, 0] > 0).astype(int)
c = TabPFNClassifier(device='cpu', N_ensemble_configurations=2).fit(X[:200], y[:200])
print('TabPFN v1 OK, test acc', ((c.predict_proba(X[200:])[:, 1] > 0.5) == y[200:]).mean())"
