#!/usr/bin/env bash
# Download the five datasets into data/.   Usage:  bash get_data.sh [hai] [skab] [smartfarm] [wdsevent] [gecco]
# (no argument = all five).  Everything is fetched with git/curl; nothing needs a login.
#   HAI 23.05      ~690 MB  github.com/icsdataset/hai (CC BY-SA 4.0) - CSVs via the Git LFS media endpoint
#   SKAB           ~18 MB   github.com/waico/SKAB
#   Smart-Farm-IDS ~19 MB   github.com/kadirileri/Smart-Farm-IDS (CC BY 4.0)
#   WDSEventDB     ~2 MB    zenodo.org/records/17547955 (CC BY 4.0)
#   GECCO 2018     ~11 MB   zenodo.org/records/3884398  (CC BY 4.0)
set -e
cd "$(dirname "$0")"
mkdir -p data && cd data
want="${*:-hai skab smartfarm wdsevent gecco}"

fetch_hai() {
  # The CSVs are Git LFS objects and the repository's LFS budget is often exhausted, so git must not try to
  # download them (GIT_LFS_SKIP_SMUDGE); they are fetched below from the media endpoint, which still serves them.
  export GIT_LFS_SKIP_SMUDGE=1
  if [ ! -d hai/graph/boiler ]; then   # sparse clone: README, technical report and the graph/ folder (physical + control-logic graphs)
    rm -rf hai
    git clone --depth 1 --filter=blob:none --sparse https://github.com/icsdataset/hai hai
    (cd hai && git sparse-checkout set --no-cone '/*' '!/hai-20.07' '!/hai-21.03' '!/hai-22.04')
  fi
  mkdir -p hai2305
  local base="https://media.githubusercontent.com/media/icsdataset/hai/master/hai-23.05"
  for f in hai-train1.csv hai-train2.csv hai-train3.csv hai-train4.csv hai-test1.csv hai-test2.csv \
           label-test1.csv label-test2.csv summary_label1.txt summary_label2.txt; do
    if [ -s "hai2305/$f" ] && [ "$(stat -c %s "hai2305/$f")" -gt 1000 ]; then continue; fi
    echo "  $f"; curl -sSL --retry 3 -o "hai2305/$f" "$base/$f"
  done
  ls -la hai2305
}
fetch_skab()      { [ -d SKAB ] || git clone --depth 1 https://github.com/waico/SKAB SKAB; ls SKAB/data; }
fetch_smartfarm() { [ -d Smart-Farm-IDS ] || git clone --depth 1 https://github.com/kadirileri/Smart-Farm-IDS Smart-Farm-IDS; ls Smart-Farm-IDS; }
fetch_wdsevent() {
  if [ ! -d WDSEventDB/WDSEventDB ]; then
    mkdir -p WDSEventDB
    curl -sSL --retry 3 -o WDSEventDB.zip "https://zenodo.org/records/17547955/files/WDSEventDB.zip?download=1"
    unzip -q -o WDSEventDB.zip -d WDSEventDB && rm -f WDSEventDB.zip
  fi
  ls "WDSEventDB/WDSEventDB"
}
fetch_gecco() {
  mkdir -p GECCO2018
  [ -s GECCO2018/1_gecco2018_water_quality.csv ] || \
    curl -sSL --retry 3 -o GECCO2018/1_gecco2018_water_quality.csv "https://zenodo.org/records/3884398/files/1_gecco2018_water_quality.csv?download=1"
  ls -la GECCO2018
}

for ds in $want; do
  echo "== $ds"
  case "$ds" in
    hai) fetch_hai ;; skab) fetch_skab ;; smartfarm) fetch_smartfarm ;; wdsevent) fetch_wdsevent ;; gecco) fetch_gecco ;;
    *) echo "unknown dataset key: $ds (use hai skab smartfarm wdsevent gecco)"; exit 1 ;;
  esac
done
echo "data ready in $(pwd)"
