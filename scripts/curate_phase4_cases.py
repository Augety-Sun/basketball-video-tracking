"""Render actual baseline masks; no invented ground-truth tracking scores."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"outputs/phase4/E0"
palette=[(255,70,70),(70,220,90),(70,140,255),(255,190,40),(210,80,250),(40,220,210),(255,110,200),(160,220,60),(190,130,60)]
cases=[]
for f,focus,description in [
 (0,[3,8],"ID3和ID8的预测Mask高度重叠；ID8来自未来帧提示，不能据此称已正确恢复首帧被遮挡球员。"),
 (20,[7,9],"ID7和ID9的预测Mask高度重叠，两个独立身份被预测到相同区域。"),
 (10200,[4,9],"510秒位置不同身份预测到相同人物的候选，结合跨帧名册复核。"),
 (18000,list(range(1,10)),"900秒画面中仍有场上人物，但全部9个身份Mask为空，说明不能声称已自动恢复所有球员。"),
 (600,[4,5],"ID4和ID5的预测Mask高度重叠（两者均非空），不同身份落在同一人物区域；跨帧名册显示其应为不同球员。")]:
    source=Image.open(ROOT/f"outputs/full_video/frames/{f:06d}.jpg").convert("RGB")
    raw=np.array(source)
    with np.load(out/f"masks/{f:06d}.npz") as z:
        masks=np.unpackbits(z["masks_packed"],axis=-1,count=960).astype(bool)
        ids=z["object_ids"].tolist()
    canvas=Image.new("RGB",(1920,574),"#161616")
    canvas.paste(source,(0,30))
    overlay=raw.copy()
    rows=[]
    for obj in focus:
        mask=masks[ids.index(obj)]
        overlay[mask]=(overlay[mask]*.45+np.array(palette[obj-1])*.55).astype(np.uint8)
        rows.append(dict(object_id=obj,mask_area=int(mask.sum())))
    rendered=Image.fromarray(overlay)
    draw=ImageDraw.Draw(rendered)
    for obj in focus:
        ys,xs=np.where(masks[ids.index(obj)])
        if len(xs):
            draw.text((int(xs.min()),max(0,int(ys.min())-15)),f"ID {obj}",fill=palette[obj-1])
    canvas.paste(rendered,(960,30))
    draw=ImageDraw.Draw(canvas)
    draw.text((8,8),f"Source frame {f} | t={f/20:.2f}s",fill="white")
    draw.text((968,8),f"Actual E0 predictions | IDs {focus}",fill="white")
    filename=f"case_{f:06d}.jpg"
    canvas.save(out/"failure_cases"/filename,quality=92)
    intersection=int((masks[ids.index(focus[0])]&masks[ids.index(focus[1])]).sum())
    union=int((masks[ids.index(focus[0])]|masks[ids.index(focus[1])]).sum())
    cases.append(dict(frame_index=f,timestamp_seconds=f/20,description=description,
        focus=rows,prediction_pair_mask_iou=intersection/union if union else None,
        image=filename,classification="prediction_diagnostic_not_GT_metric"))
(out/"failure_cases/curated_cases.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2)+"\n")
(out/"failure_cases/README.md").write_text("""# E0失败诊断
case_*.jpg左侧为原始画面，右侧为指定ID的实际预测Mask。
curated_cases.json记录具体观察；prediction_pair_mask_iou是两个预测之间重叠，
不是Mask对人工真值的IoU精度，不是ID Switch计数。
frame_*.jpg为自动异常候选，有些仅为正常出画/遮挡，并非已确认跟踪错误。
Frame0/20说明未来帧提示也可能在提示之前造成错误对应；该E0为离线多帧条件基线。
Frame600的ID4/5均非空且高度重叠，提示身份漂移/重复分配；需人工真值进一步量化。未使用预测作为真值。
""")
print(json.dumps(cases,ensure_ascii=False,indent=2))
