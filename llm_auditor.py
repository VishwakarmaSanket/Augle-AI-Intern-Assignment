"""RAG-based dataset auditor with deterministic Python analysis tools.

Set GEMINI_API_KEY to enable conversational generation. Statistical tools work offline.
"""
from __future__ import annotations
import json, os, argparse
from pathlib import Path
from typing import Any


def load_coco(path: str) -> dict[str,Any]:
    with open(path,encoding="utf-8") as f: return json.load(f)


def dataset_statistics(coco: dict[str,Any]) -> dict[str,Any]:
    counts={c["id"]:0 for c in coco.get("categories",[])}; names={c["id"]:c["name"] for c in coco.get("categories",[])}
    areas=[]; per_image={im["id"]:0 for im in coco.get("images",[])}; suspicious=[]
    for ann in coco.get("annotations",[]):
        counts[ann["category_id"]]=counts.get(ann["category_id"],0)+1
        per_image[ann["image_id"]]=per_image.get(ann["image_id"],0)+1
        x,y,w,h=ann["bbox"]; area=w*h; areas.append(area)
        im=next((i for i in coco["images"] if i["id"]==ann["image_id"]),None)
        ratio=area/(im["width"]*im["height"]) if im else 0
        if ratio<0.002: suspicious.append({"annotation_id":ann["id"],"image_id":ann["image_id"],"area":round(area,2),"image_area_ratio":round(ratio,6)})
    total_images=len(coco.get("images",[])); empty=sum(v==0 for v in per_image.values())
    return {"image_count":total_images,"annotation_count":len(coco.get("annotations",[])),
            "class_counts":{names.get(k,str(k)):v for k,v in counts.items()},"images_without_boxes":empty,
            "mean_boxes_per_image":round(len(coco.get("annotations",[]))/max(total_images,1),3),
            "mean_box_area":round(sum(areas)/max(len(areas),1),2),"suspicious_small_boxes":suspicious}


def tool_small_boxes(coco_path: str, ratio_threshold: float=.002) -> dict[str,Any]:
    coco=load_coco(coco_path); stats=dataset_statistics(coco)
    flagged=[]
    by_id={im["id"]:im for im in coco["images"]}
    for ann in coco["annotations"]:
        im=by_id[ann["image_id"]]; x,y,w,h=ann["bbox"]; ratio=(w*h)/(im["width"]*im["height"])
        if ratio<ratio_threshold: flagged.append({"annotation_id":ann["id"],"image_id":ann["image_id"],"ratio":round(ratio,6)})
    return {"threshold":ratio_threshold,"flagged_count":len(flagged),"examples":flagged[:20]}


def tool_class_imbalance(coco_path: str) -> dict[str,Any]:
    coco=load_coco(coco_path); stats=dataset_statistics(coco); counts=stats["class_counts"]
    nonzero=[v for v in counts.values() if v>0]
    return {"class_counts":counts,"imbalance_ratio":round(max(nonzero)/min(nonzero),3) if nonzero else None,
            "note":"Single-class datasets cannot establish inter-class balance; consider image-level coverage and empty-image rate."}


def build_documents(coco_path: str, metrics_path: str|None) -> list[str]:
    coco=load_coco(coco_path); docs=[]
    for im in coco.get("images",[]):
        anns=[a for a in coco.get("annotations",[]) if a["image_id"]==im["id"]]
        docs.append(f"Image {im['id']} file {im['file_name']} dimensions {im['width']}x{im['height']} has {len(anns)} annotations. Boxes: {[a['bbox'] for a in anns[:20]]}")
    docs.append("Dataset summary: "+json.dumps(dataset_statistics(coco)))
    if metrics_path and Path(metrics_path).exists():
        metrics=json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        docs.extend("Training metric epoch: "+json.dumps(row) for row in metrics)
    return docs


def answer_query(query: str, coco_path: str, metrics_path: str|None=None) -> str:
    """Retrieve relevant chunks with Chroma; answer with Gemini if configured."""
    docs=build_documents(coco_path,metrics_path)
    try:
        from sentence_transformers import SentenceTransformer
        import chromadb
        embedder=SentenceTransformer("all-MiniLM-L6-v2",device="cpu")
        client=chromadb.Client(); collection=client.get_or_create_collection("augle_audit")
        # Replace prior ephemeral collection contents for deterministic single-run demos.
        existing=collection.get()
        if existing.get("ids"): collection.delete(ids=existing["ids"])
        ids=[f"chunk_{i}" for i in range(len(docs))]
        vectors=embedder.encode(docs).tolist()
        collection.add(ids=ids,documents=docs,embeddings=vectors)
        qvec=embedder.encode([query]).tolist()[0]
        retrieved=collection.query(query_embeddings=[qvec],n_results=min(4,len(docs)))["documents"][0]
    except Exception as exc:
        retrieved=docs[:4]
        print(f"Vector retrieval unavailable; using deterministic fallback: {exc}")
    context="\n".join(retrieved)
    key=os.getenv("GEMINI_API_KEY")
    if key:
        try:
            from google import genai
            client=genai.Client(api_key=key)
            prompt=("You are a dataset quality auditor. Answer only from the evidence below. "
                    "If evidence is insufficient, say so. Cite image IDs/metric epochs when available.\n"
                    f"Evidence:\n{context}\nQuestion: {query}")
            return client.models.generate_content(model="gemini-2.0-flash",contents=prompt).text
        except Exception as exc: return f"LLM call failed ({exc}). Retrieved evidence:\n{context}"
    return "GEMINI_API_KEY not set; retrieved evidence for review:\n"+context


def main():
    p=argparse.ArgumentParser(); p.add_argument("--annotations",default="annotations/instances.json"); p.add_argument("--metrics",default="runs/metrics.json"); p.add_argument("--query")
    args=p.parse_args(); coco=load_coco(args.annotations)
    print("SCENARIO 1 — Small-box audit")
    print(json.dumps(tool_small_boxes(args.annotations),indent=2)[:5000])
    print("SCENARIO 2 — Class coverage / imbalance")
    print(json.dumps(tool_class_imbalance(args.annotations),indent=2))
    if args.query: print("RAG ANSWER\n",answer_query(args.query,args.annotations,args.metrics))

if __name__=="__main__": main()
