# Phase 2 全长视频处理验收
状态：PASS。按用户最新要求使用完整原视频，不再截取30～60秒片段。

## 实际运行结果
- 输入：/workstation2/yh/SAM2/1129视频.mp4，907.8秒，960×544，20 FPS，H.264。
- 实际逐帧导出18156张JPEG，未裁剪、未跳帧、未缩放。
- 导出耗时98.891秒，仅为解码写盘耗时，不是模型跟踪FPS。
- JPEG合计3410773521字节（约3.18 GiB），quality=95、subsampling=0，有损编码。
- 第一帧另外保存无损PNG，与原视频解码得到的像素逐一比对一致。
- 所有JPEG逐一通过PIL文件完整性检查，尺寸均960×544。
- 每帧保留原始PTS、time_base、相对时间有理数、秒值与源帧索引。
- 18156条映射逐一核对为本视频真实20 FPS时间轴，无重复、无倒退、无漏帧。
- 来源文件SHA-256及完整元数据见 outputs/full_video/video_info.json。

## 文件
- basketball_tracking/video_io.py：流式视频读取、元数据与完整逐帧导出CLI。
- outputs/full_video/frames/000000.jpg ... 018155.jpg：全片帧。
- outputs/full_video/first_frame.png：原尺寸无损第一帧。
- outputs/full_video/frames.csv：源帧与PTS映射。
- outputs/full_video/video_info.json：元数据与实际运行结果。
- scripts/run_phase2.sh：本次全片处理命令。
- scripts/validate_phase2.py：实际输出验证代码。
- reports/phase2_validation.json：结构化验收结果。
- logs/phase2/full_video.log、validation.log、run.log：实际日志。

## 格式检查
以原视频前5帧真实画面生成MP4、AVI、MOV兼容性检查文件（MPEG4编码），
三种容器均通过实际读取与5帧时间戳断言。
这些短文件仅用于格式兼容验证，正式数据始终是完整原视频。
没有据此声称支持所有可能的视频编码、可变分辨率或损坏文件；
丢失PTS或非递增PTS会明确报错，不会伪造时间戳。
中断输出不会产生PASS元数据；输出目录已存在时拒绝覆盖。

## 后续阶段
Phase 3需要人工明确首帧球员框与Object ID，不能把场边人员自动算入球员，
也不能把未经确认的身份当作人工评估真值。
尚未执行SAM全片传播，没有跟踪视频或IDF1/HOTA等质量指标。
全片长度18156帧，Phase 4应核查官方Predictor帧缓存和状态内存，避免一次预载全部
1024×1024 float32帧（仅帧张量理论约212.8 GiB），在保持完整时间轴前提下设计内存管理。
