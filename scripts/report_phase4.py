import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"outputs/phase4/E0"
s=json.loads((out/"summary.json").read_text())
v=json.loads((ROOT/"reports/phase4_output_validation.json").read_text())
assert s["status"]==v["status"]=="PASS"
rows=[]
for obj_id,stats in s["per_id_mask_observations"].items():
    rows.append(f'| {obj_id} | {stats["visible_frames"]} | {stats["empty_frames"]} | {stats["empty_runs"]} | {stats["max_empty_run"]} | {stats["large_jumps"]} |')
text=f"""# Phase 4 E0：完整原视频SAM基础传播
状态：运行及产物一致性验证通过；这不表示身份准确率达标。
本阶段未加入DINOv2、Kalman或遮挡状态机，没有自动修复ID。

## 配置与输入
- 完整1129视频.mp4，907.8秒，960×544，20 FPS，共18156帧。
- 官方SAM2.1 Hiera Large，9个全局候选ID，20个跨帧提示，提示时刻0、1.5、3、30秒。
- 离线多帧提示模式，允许使用未来标注帧进行条件传播，不是仅首帧、因果在线跟踪。
- 第30帧ID3、第60帧ID4，以及第600帧5个目标使用固定SAM图像Mask提示。
  这是明确的人工框引导分割/重新提示，不是无候选自动发现或身份恢复。
- 原始框空Mask失败日志及第一次初始化产物完整保留。
- 后续E1～E3必须复用E0/initialization_used.json及prompt_events.json的同一提示策略。

## 长视频内存管理验证
不修改官方源码/网络；替换输入帧容器为2帧LRU，保留全部条件帧和最近32帧非条件记忆。
限当前配置stride=1、num_maskmem<=32、max_obj_ptrs<=32及单向前向传播，反向传播/历史重新提示须重建状态。
真实连续61帧9对象与官方原始预载且不释放记忆的结果逐Mask比特完全一致；
这是局部实现一致性验证，不是全片身份精度证明。

## 实际运行
- 全片输出帧数：{s["frames"]}；逐对象逐帧记录：{s["total_object_frame_records"]}。
- 端到端耗时：{s["end_to_end_seconds"]:.2f}秒；端到端吞吐：{s["end_to_end_fps"]:.3f} FPS。
- 传播迭代计时：{s["propagation_seconds"]:.2f}秒；传播迭代吞吐：{s["propagation_fps"]:.3f} FPS。
- PyTorch GPU峰值allocated：{s["peak_cuda_allocated_mib"]:.1f} MiB；
  reserved：{s["peak_cuda_reserved_mib"]:.1f} MiB；进程峰值RSS：{s["host_peak_rss_mib"]:.1f} MiB。
- 端到端包括初始化、写Mask、写轨迹、画图与视频编码；传播迭代包括模型及帧读取。
  PyTorch峰值分配与缓存不是nvidia-smi整卡峰值。
- 所有NPZ的Mask面积逐条对照tracks.json；CSV完整；输出MP4完整解码且PTS逐帧匹配原视频。
- 输出视频不含音轨；所有独立目标Mask保留重叠，不通过强行互斥来隐藏ID冲突。

## 视频时间轴封装修正
原始分片MP4封装因B帧DTS处理产生0.1秒起始PTS偏移，首次完整校验检出失败。
通过codec-copy无损重封装修正，不重新运行模型、不改变Mask、不重编码画面；
修正前视频及失败校验日志均保留。最终再次逐帧校验源/输出时间轴。
端到端吞吐为首次传播与编码实测，不包括后续校验和无损重封装时间；
额外重封装耗时见reports/phase4_video_normalization.json。

## 可观测诊断（不是GT指标）
| ID | 非空Mask帧 | 空Mask帧 | 空Mask段 | 最长空段帧数 | >120像素中心突跳 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

1Hz抽样发现Mask IoU>0.5事件{s["high_mask_overlap_events_sampled_1hz"]}次，
最多保存{s["failure_snapshot_count"]}张诊断候选截图。
空Mask可能是出画、遮挡或跟丢；重新非空可能是正确恢复也可能漂移，
大位移可能是错误也可能真实运动。不能用这些数字冒充ID Switch、ID Fragmentation、IDF1或HOTA。
没有人工真实ID/Mask标注，暂不提供这些指标或Mask IoU精度。
failure_cases/只是需核对的异常候选，不是全部已人工确认的错误。

## 产物
输出位于outputs/phase4/E0/：
tracked_video.mp4、tracks.json、tracks.jsonl、trajectory.csv、masks/、
diagnostics.jsonl、failure_cases/、summary.json、run_manifest.json、
initialization_used.json、prompt_events.json。
源码：basketball_tracking/sam_runtime.py，scripts/track_phase4.py，
scripts/validate_phase4_runtime.py、validate_phase4_outputs.py、report_phase4.py。
运行日志：logs/phase4/。

## 后续
需目视抽查全片输出与异常截图，记录具体漂移、重复Mask和轨迹中断案例；
然后进入Phase5身份特征，保持E0结果不变，作为E1～E3对照。
"""
cases=json.loads((out/"failure_cases/curated_cases.json").read_text())
text += "\n## 已完成的目视抽查与具体案例\n"
text += "已检查0、30、60、270、390、510、630、750、900秒实际输出拼图。\n"
for case in cases:
    text += f'- 第{case["frame_index"]}帧（{case["timestamp_seconds"]:.2f}秒）：{case["description"]}\n'
text += "案例为预测/画面核对，未构成带真实ID的完整评估。900秒示例全部9个Mask为空，不能宣称具备无候选自动恢复能力。\n"
text += "后续DINO仅可对已有候选提取/比较特征；无可见候选时必须如实保留重新提示需求。\n"
(ROOT/"reports/phase4_report.md").write_text(text)
(out/"experiment_report.md").write_text(text)
print(text)
