import json, tempfile
from pathlib import Path
from llm_auditor import dataset_statistics, tool_small_boxes

def sample():
    return {"images":[{"id":1,"file_name":"x.jpg","width":1000,"height":1000}],
            "categories":[{"id":1,"name":"robot_arm"}],
            "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[10,10,10,10]}]}

def test_stats():
    s=dataset_statistics(sample()); assert s["image_count"]==1 and s["annotation_count"]==1

def test_small_box_tool():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"x.json"; p.write_text(json.dumps(sample()))
        result=tool_small_boxes(str(p)); assert result["flagged_count"]==1
