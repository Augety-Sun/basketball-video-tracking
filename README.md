# Basketball Video Tracking

基于公开预训练模型的篮球视频跟踪与计分候选分析后端。无前端、无微调；不使用 YOLO 或 Grounding DINO。

**当前是研究原型，尚不支持可靠的全自动个人计分。** 完整视频的 SAM 基线已运行；
存在重复 Mask、身份漂移、出画后跟丢。DINOv2 与 Phase 6 身份保护尚未证实改善效果。
所有阶段结果、失败方案与限制保留在 `reports/`，不能将运行通过理解为精度达标。

## 当前成果

| 模块 | 状态 |
|---|---|
| Phase 0–1：环境、官方模型部署与推理 | 已实际验证 |
| Phase 2：MP4/AVI/MOV 读取、原始 PTS 与帧映射 | 已实际验证 |
| Phase 3：9 个身份的多帧框与 Mask 初始化 | 已验证，参考标注不是评估真值 |
| Phase 4：完整 18,156 帧 E0 基线与可视化 | 完成；端到端约 4.78 FPS |
| Phase 5：DINOv2 外观特征与候选关联 | 4,454 条有效特征；身份区分不足 |
| Phase 6：Kalman、遮挡状态与冲突保护 | 真实数据回放通过，业务效果未达标 |
| E1–E3 完整对照、人工真值评估 | 未完成 |
| 计分与集锦 | 9 个投篮候选、5 个较强命中证据；正式个人得分未确认 |

## 仓库内容

- `basketball_tracking/`：视频读取、SAM 有界缓存、DINO 特征、身份状态管理、RT-DETR 检测和计分接口。
- `scripts/`：各阶段运行、真实数据验证、报告和视频导出脚本。
- `annotations/`：多帧身份参考、篮筐标定、计分规则和待复核事件。
- `assets/initialization_masks/`：固定重新提示所需的 20 张小型 Mask。
- `reports/`：原始服务器运行记录与依赖版本；其中历史绝对路径仅作审计记录。
- `docs/server_phase_notes.md`：阶段式开发历史说明。

原视频、模型权重、第三方完整源码、Conda 环境、全片帧、生成视频和日志不上传 Git。
原服务器数据保留，GitHub 代码副本不替换正在使用的服务器项目。

## 环境安装（Linux + NVIDIA GPU）

原实验：Python 3.10、torch 2.5.1+cu124、torchvision 0.20.1+cu124、CUDA 12.4。
首次在仓库根目录运行：

```bash
conda create --prefix ./envs/basketball-sam21 python=3.10 pip -y
conda activate ./envs/basketball-sam21
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
bash scripts/fetch_model_sources.sh
# 编译 SAM CUDA 扩展前，需要局部 CUDA_HOME 指向匹配的 CUDA 12.4 工具链。
python -m pip install --no-build-isolation -e third_party/sam2
```

后续可 `source scripts/activate_project.sh`。Conda 不在 PATH 时先设置 `CONDA_SH`。
本仓库脚本使用检出目录，GPU 默认逻辑设备 0；可通过 `CUDA_VISIBLE_DEVICES` 选择其他设备。
新机器上的完整 GPU 流程未重跑，现有结果来自 `reports/` 记录的原服务器实测。
部分阶段验证脚本有针对原视频或 A800 的断言，迁移到其他素材/硬件时需调整。

## 下载权重

```bash
mkdir -p checkpoints/rtdetr assets/phase1
curl -fL -o checkpoints/sam2.1_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
curl -fL -o checkpoints/dinov2_vitl14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
curl -fL -o checkpoints/rtdetr/rtdetr_r50vd_6x_coco_from_paddle.pth https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth
curl -fL -o assets/phase1/truck.jpg https://raw.githubusercontent.com/facebookresearch/sam2/main/notebooks/images/truck.jpg
```

版本、来源、许可边界见 [THIRD_PARTY.md](THIRD_PARTY.md)。安装脚本 `deploy_phase1.sh`
保留首次部署过程；它不是可反复运行的通用安装器。Hugging Face 下载脚本保留，但原服务器访问失败，
计分实际采用上述作者 GitHub 权重。

## 视频与阶段执行

原始输入为仓库根目录 `1129视频.mp4`，不随仓库分发。原视频 SHA-256、分辨率和时间轴见 Phase 2 报告。

```bash
source scripts/activate_project.sh
python -m basketball_tracking.video_io --input '1129视频.mp4' --output outputs/full_video
python scripts/validate_phase2.py
```

之后按阶段运行，而不是直接运行所有脚本：

1. `bash scripts/run_phase3_multiframe.sh`：生成与检查多帧 SAM 提示；参考框只适用于原视频。
2. `bash scripts/run_phase4_runtime_check.sh`：缓存方式与官方方式的连续帧结果对照。
3. `bash scripts/run_phase4.sh`、`bash scripts/finalize_phase4.sh`：E0 全片传播、封装修正与产物校验。
4. `bash scripts/run_phase5.sh`、`python scripts/validate_phase5.py`：特征和候选关联。
5. `python scripts/run_phase6_replay.py`、`python scripts/validate_phase6.py`：真实 E0 数据上的状态回放；不是完整 E3 新推理。

阶段脚本需要其前置阶段产物，部分脚本会覆盖本阶段结果；E0 与全片导出拒绝覆盖已有目录。
首次 Phase 3 多帧验证所需单帧目录可先运行 `bash scripts/run_phase3.sh` 创建。
Phase 4 采用固定多帧提示（包括未来条件帧），不是纯首帧在线跟踪。

## 计分和集锦

```bash
bash scripts/run_scoring_smoke.sh
bash scripts/run_scoring_scan.sh
python scripts/review_scoring_candidates.py
bash scripts/run_scoring_export.sh
python scripts/finalize_scoring_trial.py
```

现有篮筐标定和助手审查文件仅适用于原视频；换视频必须重做标定和核对。
规则：两分球 2 分、三分球 3 分、罚球 1 分。三分区域尚未标定，另一端篮筐不在画面中。
`annotations/scoring/assistant_review.json` 是助手目视建议，不能用作人工真实标签。
`human_decisions.json` 为空；逐事件人工确认结果、球员、类型后才能累计已确认事件得分。
规则确认不等于事件确认。个人完整比赛总分保持 `null`，不把未知计为 0。

计分短片、全片视频与个人候选集锦由脚本生成，均不在 Git 仓库中。
当前导出为无音轨试验预览；不是正式比赛的完整个人得分集锦。

## 验证与限制

原服务器阶段验收详见 `reports/phase0_report.md` 至 `reports/phase6_report.md`，
以及 `reports/scoring_trial_report.md`。失败尝试和描述子消融结果保留。
没有完整独立人工真实 ID/Mask/进球标注，因此未提供 IDF1、HOTA、真实 ID Switch 或识别准确率。
库的结构/数值/文件一致性检查不能替代业务精度评估。
