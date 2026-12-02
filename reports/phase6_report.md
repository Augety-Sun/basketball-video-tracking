# Phase6 遮挡与身份保护原型实际验证
实现/输出一致性验证通过，业务效果未达标，不能标记稳定身份目标已完成。

## 本轮范围
使用真实E0的18156帧独立目标Mask、tracks.json，以及Phase5每10帧一次的实际DINO特征关联回放。
没有重新运行SAM，没有新的候选发现，也不是完整E3对照实验。
不修改E0原结果或计分确认状态。

## 实现
- Kalman常速度状态[x,y,vx,vy]与协方差更新、Mahalanobis运动门限。
- TRACKED、OCCLUDED、LOST、REASSOCIATED、UNCERTAIN状态。
- 通过实际Mask交集/较小Mask面积>0.5判定潜在重复身份冲突，拒绝自动复用冲突候选。
- 连续观测需运动/面积门限通过；新鲜外观若明确矛盾则拒绝。
- 短时重新关联需新鲜外观>=0.88、领先次佳>=0.07、运动门限通过，并有连续两次特征采样支持。
- 2秒后停止输出位置预测；预测字段与观测字段分开，不生成虚构Mask。
- 长时间缺失保留身份，明确要求重新提示，不直接删除或用DINO凭空恢复。
- 特征库遵循Phase5保护，未启用不可靠历史更新。
- 未把这些未可靠身份用于自动记分。

## 两次实际结果
第一次框IoU判断冲突，且外观证据1秒过期即中断，过于保守，
只接受587条记录；原日志/输出保留。
第二次使用真实Mask冲突，并允许可靠运动连续观测延续：
- 总对象记录：163404。
- 接受观测：1345（约0.82%）。
- 各状态对象帧数：{'TRACKED': 1317, 'LOST': 130239, 'UNCERTAIN': 31608, 'REASSOCIATED': 28, 'OCCLUDED': 212}。
- 重新关联状态触发：28；不是28次正确身份恢复的人工真值统计。
- 存在Mask冲突的源帧数：9836。
- 所有9个身份均保留，9个重新提示请求。
- 回放耗时53.433秒；只代表CPU状态管理/Mask读取，不能当整套SAM+DINO系统FPS。

结果表明保护逻辑降低了可接受观测，不能据此声称跟踪改善。
缺少持续可靠候选、上游Mask重复/身份漂移和弱外观区分是主要未解决问题；
门限均为启发式，未以人工独立真值校准。
OCCLUDED只是缺Mask假设，无法独立区分真实遮挡、出画和跟丢。

## 验证
实际逐行核验18156帧、163404条记录，9个ID从未删除，
同帧一个候选最多归属一个身份，无观测时框/中心必须为null，
预测不当作观测，CSV记录完整。
重新提示接口validate_reprompts校验原始帧号、已知身份ID、框边界、
HUMAN_CONFIRMED状态，未经审核的真实来源标注会被拒绝。
当前重提示文件为空，未偷偷添加新标注或应用新提示。

## 文件
- basketball_tracking/occlusion.py
- scripts/run_phase6_replay.py、scripts/validate_phase6.py
- outputs/phase6/tracks.jsonl、trajectory.csv、transitions.json
- outputs/phase6/reprompt_requests.json、review_sheet.jpg
- annotations/phase6/reprompts.json
- reports/phase6_results.json、phase6_validation.json
- outputs/phase6_attempt1_overconservative/、reports/phase6_results_attempt1.json
- logs/phase6/ 两轮回放日志及验证记录

## 下一步
不进入伪造效果指标的Phase7/8验收。
应针对明确的长失踪位置，提供可见目标的重新提示候选，或额外验证不使用YOLO/GroundingDINO的人员候选来源；
任何额外候选模型必须与SAM核心、人工参考身份区分，且在所有实验中采用一致候选/提示策略。
需要独立人工真实ID/Mask标注，才能判断运动与遮挡保护究竟减少误关联还是过度拒绝。
计分仍以已导出的逐事件审查片段为依据，尚不能安全全自动分配个人总分。
