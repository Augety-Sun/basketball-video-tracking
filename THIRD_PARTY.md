# Third-party models and code

Third-party repositories and model weights are downloaded separately and are not vendored.
Their original licenses and model usage terms continue to apply.

| Component | Official repository | Recorded revision |
|---|---|---|
| SAM 2.1 Hiera Large | https://github.com/facebookresearch/sam2 | 2b90b9f5ceec907a1c18123530e92e794ad901a4 |
| DINOv2 ViT-L/14 | https://github.com/facebookresearch/dinov2 | 7764ea0f912e53c92e82eb78a2a1631e92725fc8 |
| RT-DETR R50vd | https://github.com/lyuwenyu/RT-DETR | df2a96c8c3a098567a1149bf0248da6efe6d495d |

Weight URLs and SHA-256 records are in reports/phase1_weights_sha256.txt and reports/scoring_detector_smoke.json.
The original basketball video is private input and is excluded. Small derived initialization masks
are included as inputs for reproducing this project's fixed prompts; they are not evaluation ground truth.
