#!/usr/bin/env bash
# Environment and data of one v0.5 job:  bash ci/setup.sh <dataset> <envs: comma list of v1,cur,tabicl,chronos>
set -e
ds="$1"; envs="$2"
pip install --quiet --upgrade pip
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
pip install --quiet -r requirements.txt
case ",$envs," in *,tabicl,*) pip install --quiet "tabicl==2.2.0" ;; esac
case ",$envs," in *,chronos,*) pip install --quiet "chronos-forecasting==2.3.2" ;; esac
case ",$envs," in *,v1,*) bash setup_tabpfn_v1.sh ;; esac
case ",$envs," in *,cur,*) bash setup_tabpfn_current.sh ;; esac
python -c "import torch, sklearn, numpy; print('torch', torch.__version__, '| sklearn', sklearn.__version__, '| numpy', numpy.__version__)"
bash get_data.sh "$ds"
