
base_url="https://daacdata.apps.nsidc.org/pub/DATASETS/nsidc0026_avhrr_leads_ari_v01"
target_dir="NSIDC/Data/nsidc-0026"

wget \
    --load-cookies ~/.urs_cookies \
    --save-cookies ~/.urs_cookies \
    --keep-session-cookies \
    --auth-no-challenge=on \
    -r -l1 \
    -np \
    -nd \
    -A "*.img" \
    -e robots=off \
    -P "${target_dir}" \
    "${base_url}"/

wget \
    --load-cookies ~/.urs_cookies \
    --save-cookies ~/.urs_cookies \
    --keep-session-cookies \
    --auth-no-challenge=on \
    -r \
    -np \
    -nH \
    --cut-dirs=3 \
    -R "index.html.*" \
    -e robots=off \
    -P "${target_dir}" \
    "${base_url}"/1992/

