import json, statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]
r=json.loads((root/"reports/phase1_inference.json").read_text())
assert r["status"]=="PASS"
rows=[]
for key,label in [("sam2_image","SAM 2.1 Hiera Large 图像分割"),("sam2_video_api","SAM 2.1 Video Predictor 单帧接口"),("dinov2_vitl14","DINOv2 ViT-L/14")]:
    m=r["models"][key]
    warm=m.get("warm_inference_seconds")
    first=m.get("cold_inference_seconds",m.get("single_frame_init_prompt_propagation_seconds"))
    rows.append(f'| {label} | {m["load_seconds"]:.3f} | {first:.3f} | {statistics.mean(warm):.3f} | {m["memory"]["peak_allocated_mib"]:.1f} |' if warm else
                f'| {label} | {m["load_seconds"]:.3f} | {first:.3f} | 不适用 | {m["memory"]["peak_allocated_mib"]:.1f} |')
sam=(root/"reports/phase1_sam2_commit.txt").read_text().strip()
dino=(root/"reports/phase1_dinov2_commit.txt").read_text().strip()
text=f"""# Phase 1 模型部署验收

状态：PASS。完成官方预训练权重真实推理，未进入 Phase 2。

## 来源与隔离
- SAM：https://github.com/facebookresearch/sam2 ，commit {sam}
- DINOv2：https://github.com/facebookresearch/dinov2 ，commit {dino}
- SAM 2.1 Hiera Large：https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
- DINOv2 ViT-L/14：https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
- 权重本地 SHA-256 记录于 phase1_weights_sha256.txt；不是官方公布哈希的独立校验。
- 独立环境 envs/basketball-sam21，未修改系统驱动、系统 nvcc 或其他项目环境。
- 新增项目内 nvcc 12.4.131，SAM 扩展严格编译成功，实际 connected-components CUDA 内核运算通过。
- DINOv2 通过固定官方源码的本地 torch.hub 入口加载，strict=True 加载全部预训练参数。
- 使用官方 PyTorch attention 路径，禁用可选 xFormers，未安装训练依赖或进行微调。

## 实测
设备 NVIDIA A800-SXM4-80GB，按 UUID 选择；torch 2.5.1+cu124，
torchvision 0.20.1+cu124；参数 FP32，推理 BF16 autocast。
素材为官方 truck.jpg（1800×1200），框 [425,600,700,875]，提示车轮。

| 模型/检查 | 加载秒 | 首次调用秒 | 后续3次平均秒 | 峰值 allocated MiB |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

加载耗时包括构建、读取本地权重和放入 GPU；不包括下载，受文件缓存影响。
图像分割调用包括 set_image 与 predict；DINO 输入 518×518，计时不含图像预处理。
Video API 耗时包含单帧读取、初始化、框提示和单帧传播。
各项计时均做 CUDA synchronize，3 次后续调用仅为运行验证，不能外推实际视频 FPS。
显存数字是同一进程按阶段 reset_peak_memory_stats 后的 PyTorch 峰值分配，
包括该阶段加载与推理；不等同于整卡显存或独立进程模型最低需求。
reserved 显存与 nvidia-smi 进程快照另见 JSON，nvidia-smi 快照不是采样峰值。

## 输出检查
- 图像 Mask 非空、形状与输入一致，score/logits 有限；
  outputs/phase1/sam2_mask.png 与 sam2_overlay.jpg 已保存，目视检查与提示车轮一致。
- Video Predictor 对单张真实照片构成的单帧目录初始化 Object ID 1 并传播成功；
  仅用于模型 API 验证，不构成实际视频多目标跟踪结果。
- DINOv2 输出形状 [1,1024]，特征有限，归一化范数约 1；
  outputs/phase1/dinov2_feature.npy 已保存。
- 无人工真值，不报告 Mask IoU、IDF1、HOTA 或其他跟踪效果指标；
  JSON 的 predicted_iou 是模型估计分数，不是人工真值指标。
- pip check 无冲突。

## 发现的问题与修正
- 扩展测试初次输入 [N,H,W]，官方内核要求 [N,1,H,W]。
  已修正测试输入并完整重跑，通过面积为 36 的连通域断言；
  原始失败日志保留于 logs/phase1/inference_attempt1.log。
- xFormers 缺失警告来自有意禁用可选加速组件；实际 DINO 推理已通过。
- 已解决 Phase 0 的旧 nvcc 不匹配问题，仅在项目脚本局部设置 CUDA_HOME/PATH。

## 复现与审计
- bash scripts/run_phase1_validation.sh
- scripts/deploy_phase1.sh：本次部署命令存档（首次安装脚本，目录已存在时不要直接重复执行）
- scripts/validate_phase1.py：真实推理与断言
- reports/phase1_inference.json：完整数值
- reports/phase1_pip_freeze.txt、phase1_environment.yml、phase1_conda_explicit.txt：依赖版本
- logs/phase1/：下载、安装、编译、推理原始日志

## 下一步（未执行）
Phase 2：实现视频读取、元数据、抽帧、时间戳管理；
使用一段 30～60 秒真实固定侧拍篮球视频验证，支持 MP4/AVI/MOV。
需要明确测试视频路径；尚未发现或选择比赛素材。
"""
(root/"reports/phase1_report.md").write_text(text)
print(text)
