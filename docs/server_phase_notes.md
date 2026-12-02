# 篮球视频零样本多目标跟踪后端
当前已完成 Phase 0（环境）与 Phase 1（模型部署）。尚未实现视频处理和多目标跟踪，不应把部署验证解释为跟踪效果。

## 已部署
- 官方 SAM 2.1 Hiera Large，源码 third_party/sam2。
- 官方 DINOv2 ViT-L/14，源码 third_party/dinov2，通过本地 torch.hub 加载。
- 权重位于 checkpoints/，提交及 SHA-256 位于 reports/。
- 独立 Conda 环境 envs/basketball-sam21，Python 3.10、PyTorch 2.5.1 CUDA 12.4。
- 只进行预训练模型推理，无微调，无 YOLO/Grounding DINO。

## 激活与验证
服务器项目根目录 /workstation2/yh/SAM2：
```bash
source scripts/activate_project.sh
bash scripts/run_phase1_validation.sh
```
验证脚本固定使用 A800 UUID，运行前检查 GPU 是否可用。
官方照片验证会覆盖 outputs/phase1/ 和 reports/phase1_inference.json；
如需保留历史结果，请先备份输出和日志。
报告由实际 JSON 生成：python scripts/report_phase1.py。

## 阶段记录
- reports/phase0_report.md：环境验收。
- reports/phase1_report.md：模型加载、真实推理、显存口径与限制。
- logs/phase0/、logs/phase1/：安装及验证原始日志。
- outputs/phase1/：实际 Mask、可视化和 DINO 特征。
- scripts/deploy_phase1.sh：本次首次部署命令存档，不适合直接重复安装。
- phase1_pip_freeze.txt 记录含 editable SAM 源码的环境；复现还需对应官方仓库提交。
后续各阶段应分别更新依赖记录与验收报告。

## 下一阶段输入
Phase 2 需要 30～60 秒固定侧拍真实篮球视频，格式 MP4、AVI 或 MOV。
Phase 3 需要人工初始化 6～10 名球员框；质量评估另需人工真实 ID/Mask 标注。
当前没有人工真值和篮球跟踪结果，因此没有 IDF1、HOTA、ID Switch 或 Mask IoU 指标。

## Phase 2 已验收：完整原视频
依据用户最新要求，正式使用完整907.8秒、18156帧视频，无裁剪、无跳帧。
详细结果见 reports/phase2_report.md；全部帧及时间戳映射位于 outputs/full_video/。
```bash
python -m basketball_tracking.video_io --input "1129视频.mp4" --output outputs/another_full_export
python scripts/validate_phase2.py
```
导出目录必须不存在，避免覆盖结果。下一阶段需要人工确认球员初始化框与ID。

## Phase 3 多帧初始化修订
当前入口为 annotations/active_initialization.json，
实际名册为 annotations/initialization_multiframe.json；替代仅首帧7人的旧草稿。
在36个时刻目视检查后整理为9个候选身份、20个跨帧观察框；
同一人复用ID，新增遮挡候选可在清晰帧加入。
真实SAM图像分割及Video Predictor提示验证通过，2次空框Mask有显式Mask重新提示记录。
完整依据与限制见 reports/phase3_report.md；这些初始化草稿不是评估真值。
复现：bash scripts/run_phase3_multiframe.sh。

## Phase 4 已完成：E0完整视频基线
输出目录 outputs/phase4/E0/：
- tracked_video.mp4：完整18156帧彩色Mask、ID及轨迹视频（无音轨）。
- tracks.json / tracks.jsonl / trajectory.csv：9对象共163404条逐帧记录。
- masks/：逐帧独立目标Mask，空目标保留空Mask、不伪造位置。
- failure_cases/：实际重复Mask、漏跟及未恢复候选。
- experiment_report.md：实测与限制；完整日志 logs/phase4/。
阶段报告 reports/phase4_report.md，逐帧产物核验 reports/phase4_output_validation.json。
实测端到端4.783 FPS，PyTorch峰值allocated约1845.6 MiB。
E0仍有身份漂移、重复Mask和漏跟，不能宣称稳定ID目标已实现。
尚无人工真实ID/Mask评估，不报告IDF1/HOTA/真实ID切换等指标。
原始分片MP4有0.1秒封装偏移，已无损重封装修正并完整验证，修正前文件保留。
端到端FPS不含后续校验和重封装时间。
运行：bash scripts/run_phase4.sh（拒绝覆盖已有E0目录）。
后处理：bash scripts/finalize_phase4.sh。
下一阶段为DINOv2候选外观特征；无候选时不能假装身份已恢复。

## Phase 5 与计分试验
Phase5实际完成4454条DINOv2特征及候选关联，详见 reports/phase5_report.md。
特征区分不足，自动可信图库更新被保护关闭；未证明E1优于E0。
计分试验对完整视频扫描得到9个候选，已导出 outputs/scoring_trial/clips/ 审查短片。
规则：两分2、三分3、罚球1。5个候选有较强目视命中证据，1个碰框误报，3个不确定。
个人归属均为审查建议，不是自动确认；未将未确认事件计入总分。
正式得分需要填写 annotations/scoring/human_decisions.json，详见 reports/scoring_trial_report.md。
未知完整比赛个人总分为null；不能把仅可见篮筐的候选当作全场统计。
Phase6与完整E1～E3对照评估尚未执行。

## Phase6 原型：效果未达标
真实E0候选+Phase5特征的全片状态回放已实现并验证，未重新运行SAM。
Kalman、5态身份管理、真实Mask冲突检测、预测/观测区分和重新提示请求均已实现。
第二轮仅接受1345/163404条观测，不代表稳定身份目标完成；不能伪称E3改善。
报告 reports/phase6_report.md，状态 reports/phase6_status.json，原始输出 outputs/phase6/。
下一步需解决可靠候选与人工独立评估，不能只放宽身份门限后自动计分。
