# Phase 3 首帧初始化
状态：实际推理通过，人工对象范围核对待完成。尚未进入Phase4。

输入为完整原视频第0帧。用户确认只跟踪比赛球员、排除场边人员。
annotations/initialization.json 是助手目视候选草稿，不是已确认人工标注，不是评估真值。
首帧7个不同候选人物分配唯一Object ID 1～7，通过官方SAM2.1 Hiera Large
Video Predictor add_new_points_or_box逐个提示，再在首帧统一传播验证。
这里只加载首帧验证初始化；全片处理范围仍为18156帧，不改变用户完整原视频要求。

实测：A800，BF16，初始化及模型加载共3.332秒；PyTorch峰值allocated约1643.5 MiB。
7个Mask均非空，输出形状正确、logits有限；ID2与ID3的Mask交集5像素，IoU约0.00112。
不能将此Mask重叠检查当作人工真值精度或长期ID稳定性指标。
已目视确认7个彩色Mask分别覆盖不同候选人物。

待核对：
- 已编号7人是否均为比赛球员。
- 最左侧边线附近人物是否参与比赛（白框区域）。
- 白色7号身后严重遮挡的人物是否应新增跟踪ID（白框区域）。
不能未经核对将这些人物认定为场边人员或完全漏掉的比赛球员。

输出：
- annotations/initialization.json：xyxy像素框、唯一Object ID、描述、待核对区域。
- outputs/phase3/first_frame_review.png：候选框与实际Mask的编号图。
- outputs/phase3/mask_id_*.png：逐目标二值Mask。
- outputs/phase3/first_frame_masks.npz：全部Mask和Object ID。
- reports/phase3_initialization.json：实际Mask框、中心、面积、显存和耗时。
- scripts/initialize_phase3.py、run_phase3.sh：实际执行代码。
- logs/phase3/initialization.log：完整实际日志。
