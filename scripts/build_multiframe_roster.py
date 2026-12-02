import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
a=json.loads((root/"annotations/initialization.json").read_text())
roster=[]
for o in a["objects"]:
    roster.append(dict(object_id=o["object_id"],description=o["description"],
        observations=[dict(frame_index=0,bbox=o["bbox"],origin="assistant_visual_initialization")]))
extra={
1:[(600,[204,233,269,438])],
2:[(600,[548,255,609,386])],
3:[(30,[290,265,334,366]),(600,[321,268,365,368])],
4:[(60,[407,265,445,375])],
5:[(60,[288,277,385,384])],
6:[(600,[16,240,95,411])],
7:[(60,[374,253,424,379])]}
for o in roster:
    o["observations"] += [dict(frame_index=f,bbox=b,origin="assistant_multiframe_visual_merge",
        evidence="temporal neighborhood and jersey/shorts/shoes; provisional, not human GT") for f,b in extra[o["object_id"]]]
roster += [
 dict(object_id=8,description="深蓝色背心、黑短裤、浅色鞋；首帧白7号身后遮挡，随后清晰可见",
      observations=[dict(frame_index=f,bbox=b,origin="assistant_multiframe_visual_merge") for f,b in
        [(30,[175,262,208,367]),(60,[246,268,287,367]),(600,[151,261,194,375])]]),
 dict(object_id=9,description="黑色USA字样球衣、浅色短裤；篮下遮挡后清晰出现",
      observations=[dict(frame_index=f,bbox=b,origin="assistant_multiframe_visual_merge") for f,b in
        [(30,[489,269,538,380]),(60,[438,263,503,399])]])]
result=dict(schema_version=2,source_video=a["source_video"],source_sha256=a["source_sha256"],
    image_width=960,image_height=544,coordinate_format="xyxy_pixels",
    scope="full_original_video",review_status="ASSISTANT_MULTIFRAME_DRAFT_NOT_HUMAN_GT",
    selected_inspection_seconds=[0,.5,1,1.5,2,3,4,5,6,8,10,15,20,30,45,60,75,90,105,120,135,150,165,180,210,270,330,390,450,510,570,630,690,750,810,870],
    objects=roster,
    exclusions=[dict(description="灰色上衣蓝袖、黑短裤场上工作人员/裁判",status="excluded_from_player_roster"),
                dict(description="靠墙坐着及边线驻留人员",status="excluded_unless_later_playing_evidence")],
    unresolved=[dict(description="最左边白色上衣人员与后续人员是否参加比赛尚不确定，未强行合并",
                    status="unresolved_role"),
                dict(description="36个时刻抽样不证明全片球员名册穷尽；未确认新人物保留局部候选，不能直接复用已有ID",
                    status="roster_completeness_unverified")],
    notes=["ID1-7沿用原草稿编号，新增遮挡球员ID8/9。","不是DINO关联结果；Phase5尚未执行。",
           "多帧框为可审核初始化草稿，不是评估真值。后续实验必须共享同一版提示。",
           "不同帧给同一人重复提示始终复用object_id；新增身份可从清晰出现帧开始。",
           "仅服装相似且缺少连续证据时不声称已完成身份恢复。"])
(root/"annotations/initialization_multiframe.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print("ROSTER",len(roster),"PROMPTS",sum(len(x["observations"]) for x in roster))
