# 计分与个人集锦可行性试验
完成全片真实篮球检测和候选短片输出；自动个人计分尚未达到可靠可用状态。

## 用户确认的规则
普通两分球2分，三分球3分，罚球1分。
球场投影/三分线尚未标定，因此不能直接从人物框中心确定两/三分。
视频有疑似罚球站位，不能一律算作2分；是否正式比赛、是否有效判罚仍需事件复核。

## 实际扫描
官方作者RT-DETR R50vd COCO预训练模型，未微调，无YOLO/Grounding DINO。
每帧同时检测完整画面和篮筐局部区域，18156帧共36312张模型输入。
扫描1450.25秒，约12.52源帧/秒，A10峰值PyTorch allocated1908.9 MiB。
模型commit及权重SHA-256见scoring_detector_smoke.json。
Hugging Face不可达，改用作者GitHub发布权重；原网络失败日志保留。
官方训练数据导入与新torchvision不兼容，仅在项目推理入口注册core/nn/zoo，
绕过无关旧训练增强；未改官方网络结构、未降级环境。
低阈值误检墙面标志明显，检测通过运动连续性、尺寸、篮圈穿越条件提名候选；
检测概率不是进球概率，二维穿越也不能证明真实穿筐。

## 9个候选的助手目视核对
| 候选 | 时间秒 | 初步观察 | 建议归属 |
|---|---:|---|---|
| 0001 | 114.00 | 较强命中证据，疑似罚球 | ID7（白色8号） |
| 0002 | 121.75 | 碰框弹出，拒绝误报 | 待定 |
| 0003 | 218.30 | 近篮下遮挡，待复核 | 待定 |
| 0004 | 320.15 | 穿网证据不充分，待复核 | 待定 |
| 0005 | 414.00 | 较强命中证据，疑似罚球 | ID6（白色22号） |
| 0006 | 503.40 | 较强命中证据，疑似罚球 | ID1（白色7号） |
| 0007 | 620.05 | 较强命中证据，两/三分待核对 | 待定 |
| 0008 | 760.85 | 篮圈附近弹动，最终结果待复核 | 待定 |
| 0009 | 825.40 | 较强命中证据，疑似罚球 | ID2（白色21号） |

这5个“较强证据”不是人工确认的真实标签、不是自动识别准确率。
只审查算法提出的候选，未完整人工标注全片，因此不能报告召回率、漏检数或可靠精确率。
4个疑似罚球按用户规则名义分值可为1分，但尚未计入正式个人统计；
相关片段和建议归属位于personal_candidate_highlights.json。
不能按9个候选算9次得分，也不能把0个正式确认事件理解成比赛0进球。

## 视频与个人统计
9个真实候选短片已生成，每个141帧、7.05秒，20FPS；
逐个重新解码并核对全部时间戳，来源区间为候选前4秒到后3秒（含事件帧）。
当前为无音轨审查短片，不是已交付的保留原声个人正式集锦。
个人统计接口必须接收逐事件HUMAN_CONFIRMED决定，助手草稿会被拒绝；
结果保留完整比赛总分null，避免将未确认当作0。
接口支持确认两/三分/罚球及球员后累加分数、生成个人集锦区间并合并重叠。
目前确认规则不等于确认每个候选，正式个人得分仍不可用。
个别片段可按建议球员归属作候选集锦索引，但不能标成正式得分集锦。

## 视角限制
只覆盖画面中的主篮筐，排除相邻篮筐。另一端篮筐不在画面中，无法重建其进球，
不能给出全场完整个人得分。空场、球出画、篮圈遮挡均会导致漏检。
后续应增加篮网时序证据，改进碰框/穿网判断、真实出手定位与球员身份核对，
再独立标注完整可见进球，测量漏检、误报、归属和分值错误。

## 文件
- annotations/scoring/court_config.json：篮筐与规则。
- annotations/scoring/assistant_review.json：助手逐候选草稿，不是人工GT。
- annotations/scoring/human_decisions.json：逐事件人工确认接口，当前为空。
- basketball_tracking/ball_detector.py、scoring.py。
- scripts/scan_scoring_video.py、review_scoring_candidates.py、
  export_scoring_trial.py、finalize_scoring_trial.py。
- outputs/scoring_trial/ball_detections.jsonl、event_candidates.json、events_review.csv。
- outputs/scoring_trial/review/：篮筐密集帧与出手上下文。
- outputs/scoring_trial/clips/：9个真实审查短片。
- outputs/scoring_trial/personal_scores.json、personal_candidate_highlights.json、
  personal_highlight_plan.json、clip_manifest.json。
- reports/scoring_trial_scan.json、scoring_trial_validation.json。
- logs/scoring_trial/：实际失败、修复、推理、扫描、导出与校验日志。
