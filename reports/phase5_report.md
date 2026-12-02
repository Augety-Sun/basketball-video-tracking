# Phase 5 DINOv2身份特征与候选关联
实现及实际产物验证通过；身份改善尚未证实。未进入Phase6，未冒充完整E1实验。

## 实际运行
完整18156帧视频作为来源，每10帧抽取一次特征，共1816个时刻。
SAM E0的16344个对象Mask样本中，11890个被质量规则过滤，
保留4454条1024维单位向量；20个初始化参考覆盖9个球员ID。
过滤包含空Mask、重叠、面积/尺寸、截断、稀疏、低纹理/清晰度；
这些几何规则并不能准确量化真实遮挡程度，仍可能保留错人Mask。
检测到468个抽样时刻没有可用候选，明确没有自动发现或恢复目标。
外观余弦相似度+一对一Hungarian产生871条阈值通过的候选，
其中190条建议不同于原SAM ID，其余3583条保持外观身份不确定。
这些是候选建议，不是871次正确恢复，也不是190次已纠正ID切换。

## 模型与保护
官方预训练DINOv2 ViT-L/14，固定Phase1源码/权重，无微调。
Mask外背景填均值，保持比例补边到224×224，CLS向量L2归一化。
相似度门槛0.80、最佳/次佳差值0.04，阈值未经人工独立真值校准。
参考图库保持不变，查询历史单独保存。
初始化参考留一对照仅9/20次返回相同参考ID，低于保护阈值，因此自动可信图库更新被禁用。
这是同一小组参考之间的一致性诊断，不是独立测试准确率。

## 方案比较及不足
首轮CLS+Mask加权patch池化参考一致性5/20，结果完整保留于phase5_attempt1_mix及对应报告。
比较masked CLS、patch pooling、二者混合、bbox CLS、224/518分辨率、
空间HSV以及融合，结果全部保存在phase5_descriptor_ablation.json。
masked CLS 224为9/20，bbox CLS 224为10/20；更高分辨率没有改善该参考组。
最终保留满足可见Mask区域提取要求的masked CLS，不把微小探索差异当成泛化改善。
先前混合方案历史更新结果保留但不用于最终可信图库。
通用DINO特征对低分辨率、相似服装和前后姿态的身份区分仍不足，
不能仅提高匹配数量就声称效果改善。

最终运行84.325秒，PyTorch峰值allocated1897.4 MiB。
仅特征/关联开销，不是全系统FPS。所有4454条向量形状、有限性、范数、
1816条关联帧索引、每帧身份唯一性及无候选不恢复约束均实际验证。
没有修改E0，没有生成伪装成E1的全片结果，没有IDF1/HOTA提升结论。

## 文件
- basketball_tracking/appearance.py
- scripts/run_phase5_features.py、validate_phase5.py、ablate_phase5_descriptors.py
- outputs/phase5/anchor_features.npz、anchor_metadata.json、anchor_review.jpg
- outputs/phase5/candidate_features.npz、quality.jsonl、associations.jsonl
- outputs/phase5/gallery.npz、gallery_history.json
- reports/phase5_results.json、phase5_validation.json、phase5_descriptor_ablation.json
- logs/phase5/：两轮实际运行与验证日志。
下一步应结合人工独立身份核对、运动与遮挡状态管理；Phase6尚未执行。
