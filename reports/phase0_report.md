# Phase 0 环境验收
仅完成环境创建和真实 CUDA 运算检查；尚未执行模型加载、视频跟踪或质量评估。

## 硬件
- Ubuntu 20.04.6 LTS / Linux 5.15.0-139-generic，x86_64。
- 双路 Xeon Silver 4310，48 逻辑 CPU。
- RAM 251 GiB，检查时可用约 243 GiB；项目磁盘可用约 1.7 TiB。
- 6 张 NVIDIA A10（23028 MiB/张），1 张 A800-SXM4-80GB（81920 MiB）。
- 初始检查每卡使用约 14 MiB，未见计算任务；资源状况仅代表检查时刻。
- NVIDIA 驱动 570.133.07，nvidia-smi 显示驱动支持 CUDA 12.8。

## 独立环境与实测
- 路径：/workstation2/yh/SAM2/envs/basketball-sam21
- Python 3.10.22；torch 2.5.1+cu124；torchvision 0.20.1+cu124。
- PyTorch CUDA runtime 12.4；cuDNN 9.1.0。
- 7 张卡逐一运行 256×256 CUDA 矩阵乘法并检查结果，全部 PASS。
- 7 张卡 BF16 支持检查为 true；本次未执行 BF16 模型推理。
- pip check：No broken requirements found。
- 运算测试峰值张量分配为每卡 9,110,016 字节；不代表模型显存需求。
- PyTorch 逻辑设备 0 为 A800，但 nvidia-smi 物理设备 4 为 A800。
  后续应通过 phase0_gpu_inventory.csv 中 UUID 选择 GPU，再确认设备名称。

## 问题与处理
- base 环境 Python 3.13.9，原有 PyTorch 2.7.0+cu128，CUDA available=True；
  仅只读检测，未修改或复用其依赖。
- Conda 26.5.0 默认插件 anaconda-anon-usage 加载报错。
  仅对项目会话设置 CONDA_NO_PLUGINS=true 并使用 conda --no-plugins 和 classic solver；
  未修复、升级或修改 base 与全局配置。
- 首次把 --no-plugins 放在子命令后导致参数错误；重试放至 conda 后后创建成功，
  原始失败与重试日志均保留。
- 默认 nvcc 是 10.1.243，另发现 /usr/local/cuda-11.3。
  它们不匹配 PyTorch CUDA 12.4；Phase 0 的运行时运算已通过，
  但 SAM CUDA 扩展编译尚未验证。
- Phase 1 需在项目内安装匹配的 CUDA 12.4 工具链并局部设置 CUDA_HOME/PATH，
  不替换系统 nvcc，不修改其他环境。
- Conda 导出警告 pip 包无法仅由 Conda 锁定，因此同时保留 pip freeze、Conda explicit 与 YAML。

## 文件
- logs/phase0/host_check.log：硬件与系统原始输出
- logs/phase0/base_torch.log：base 环境只读检查
- logs/phase0/conda_create*.log：环境创建日志
- logs/phase0/pytorch_install.log：安装日志
- logs/phase0/cuda_check.log：真实 GPU 运算输出
- logs/phase0/pip_check.log：依赖一致性检查
- reports/phase0_environment.json：结构化实测结果
- reports/phase0_pip_freeze.txt：全部 pip 包版本
- reports/phase0_conda_explicit.txt：Conda 包精确记录
- reports/phase0_environment.yml：环境导出
- reports/phase0_gpu_inventory.csv：GPU UUID 与物理编号
- scripts/check_environment.py：可重复运行的检查代码

## 下一步（尚未执行）
按 Phase 1 部署官方 SAM 2.1 Hiera Large 与 DINOv2 ViT-L/14，
固定官方仓库 commit、下载权重并记录校验值，
分别实际加载和推理、记录耗时及峰值显存。
不做微调，不安装 YOLO/Grounding DINO，不进入视频与身份恢复开发。
官方依据：https://github.com/facebookresearch/sam2 （Python>=3.10, torch>=2.5.1, torchvision>=0.20.1）
DINOv2：https://github.com/facebookresearch/dinov2
