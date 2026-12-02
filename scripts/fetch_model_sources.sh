#!/usr/bin/env bash
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p third_party
fetch_source() {
    local name="$1" url="$2" revision="$3"
    if [[ -e "third_party/$name" ]]; then
        [[ "$(git -C "third_party/$name" rev-parse HEAD)" == "$revision" ]] || {
            echo "Existing $name revision differs; refusing to overwrite" >&2; return 1;
        }
    else
        git clone "$url" "third_party/$name"
        git -C "third_party/$name" checkout --detach "$revision"
    fi
}
fetch_source sam2 https://github.com/facebookresearch/sam2.git 2b90b9f5ceec907a1c18123530e92e794ad901a4
fetch_source dinov2 https://github.com/facebookresearch/dinov2.git 7764ea0f912e53c92e82eb78a2a1631e92725fc8
fetch_source rtdetr https://github.com/lyuwenyu/RT-DETR.git df2a96c8c3a098567a1149bf0248da6efe6d495d
