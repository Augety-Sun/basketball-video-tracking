# Phase 3 多帧候选合并与初始化
本报告替代单帧初始化结论；旧报告存于phase3_firstframe_report_archived.md。
用户要求多挑几帧，将遮挡前后同一人合并，完整原视频处理范围不变。

## 多帧检查
检查36个时刻：开场0、0.5、1、1.5、2、3、4、5、6、8、10、15秒，
早段20～180秒多个时刻，中后段210～870秒多个时刻。
图像索引及全部时刻在annotations/initialization_multiframe.json。
将球衣、短裤、球鞋及开场邻近时刻位置变化作为目视对应依据。
已检查逐人跨帧裁剪对照图，同一人多次出现复用ID，不重复注册。
没有用DINO冒充候选发现或身份恢复；Phase5尚未执行。

## 候选名册
沿用原ID1～7：
1. 白色7号、黑短裤。
2. 白色21号、花纹短裤（修正原先不明确描述）。
3. 黑色背心、短裤白色边、浅色鞋。
4. 黑色短袖、粉色鞋。
5. 黑色背心、花纹短裤、黄色鞋。
6. 白色22号、绿色短裤。
7. 白色球衣、深色侧条短裤、红色鞋。
补充：
8. 深蓝背心、黑短裤、浅色鞋，首帧白7号身后遮挡，后续清楚出现。
9. 黑色USA球衣、浅色短裤，篮下遮挡后清楚出现。
这里9人是多帧候选名册，不声称全片一定只有9人。
左侧边缘人物角色仍有不确定性，未将其强行并入任何已有ID。
蓝袖灰上衣场上工作人员/裁判不纳入球员名册。

## 实际模型检查
- 9个全局ID，20个跨帧框（源帧0、30、60、600）。
- 20次SAM2.1 Hiera Large图像框分割均输出非空且有限的Mask。
- 使用原视频连续0～60帧构建Phase3 API验证状态；未改变正式全片输入。
- 15次官方Video Predictor多帧提示验证通过，同一对象反复提示保持同一ID；
  新对象8、9在第30帧提示，不要求首帧一定可见。
- ID3第30帧、ID4第60帧直接框提示输出空Mask。
  保存了失败日志，显式用同一框实际SAM图像推理Mask调用add_new_mask重新提示后通过。
  此为有已知位置与Mask的重新提示，不是无候选自动身份恢复。
- 约8.358秒，PyTorch峰值allocated约2229.2 MiB，包含图像与Video模型分阶段检查，
  不是全片跟踪速度/显存。
- 尚未运行全片传播或计算真实ID评估指标。

## 审核边界
该JSON是助手目视形成的初始化草稿，不是人工标注真值。
36时刻抽样不能保证完整穷尽所有比赛人员；
远隔时刻只有衣服相似的对象不能直接宣称已完成身份确认。
后续新候选须保留局部候选与证据，不可为满足人数上限强行并入已有ID。
后续E0～E3应共享相同多帧提示与Mask重新提示记录，并披露提示次数和时刻。
遮挡时刻不得把球员框/Mask凭空填入，后出现者可从清晰帧加入。

## 文件
- annotations/active_initialization.json：当前使用多帧方案的入口说明。
- annotations/initialization_multiframe.json：9个ID、20个观察框和证据来源。
- scripts/build_multiframe_roster.py：多帧名册草稿构建。
- scripts/initialize_multiframe.py、run_phase3_multiframe.sh：实际模型验证。
- outputs/phase3/multiframe/identity_observation_cards.jpg：逐人跨帧对照图。
- outputs/phase3/multiframe/opening.jpg、early.jpg、whole.jpg：36时刻检查拼图。
- outputs/phase3/multiframe/mask_f*_id*.png：实际SAM Mask。
- reports/phase3_multiframe.json：实际检查数值和两次重新提示记录。
- logs/phase3/multiframe_attempt1.log、multiframe_attempt2.log：原始失败与诊断日志。
- logs/phase3/multiframe.log：最终实际验证日志。
