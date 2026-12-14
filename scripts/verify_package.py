"""Cross-check generated figures, archived code, Word and PowerPoint against records."""
import sys, json, hashlib, zipfile
from pathlib import Path
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/".deps")]
from docx import Document
from pptx import Presentation
from src.utils import file_hash,read_json,write_json
from scripts.classroom import explain
import pandas as pd
import shutil

def check_package() -> None:
    dest=Path("submission")
    a=Path("results/formal/analysis")
    r=dest/"05_reproducibility"
    doc=Document(dest/"01_report/Final_Research_Report.docx")
    ppt=Presentation(dest/"03_presentation/Entropic_and_Dynamic_Pruning_Experiments.pptx")
    md=(dest/"01_report/Final_Research_Report.md").read_text(encoding="utf8")
    assert len(ppt.slides)==21 and len(doc.inline_shapes)==16
    images=read_json(a/"figures/figure_manifest.json")
    assert sorted(i["number"] for i in images)==list(range(1,17))
    doc_images={hashlib.sha256(rel.target_part.blob).hexdigest() for rel in doc.part.rels.values() if "image" in rel.reltype}
    exp=explain(a)
    for im in images:
        num=im["number"]
        assert im["sources"] and all(file_hash(k)==h for k,h in im["sources"].items())
        png=Path(im["path"])
        sha=file_hash(png)
        assert sha==file_hash(dest/"03_presentation/figures"/png.name)
        assert sha in doc_images
        slide=ppt.slides[num+2]
        assert sha in [hashlib.sha256(sh.image.blob).hexdigest() for sh in slide.shapes if sh.shape_type==13]
        finding=exp[num][2]
        assert finding in md and finding in slide.notes_slide.notes_text_frame.text
        assert finding in "\n".join(sh.text for sh in slide.shapes if sh.has_text_frame)
        assert any(finding in p.text for p in doc.paragraphs)
    for file in a.glob("*.csv"):
        assert file_hash(file)==file_hash(dest/"04_results"/file.name)
    with zipfile.ZipFile(dest/"02_code/reproducible_source.zip") as arc:
        assert arc.testzip() is None
        for name in arc.namelist():
            assert Path(name).read_bytes()==arc.read(name),name
    proof=read_json("results/audit/numerical_validation.json")
    assert proof["replayed_conditions"]==510 and proof["mismatched_classes"]==0
    audit=read_json("results/audit/formal/final_audit.json")
    assert audit["failed_checks"]==0 and audit["valid_formal_runs"]==42
    for name in ("numerical_validation.json","replayed_predictions.csv","pytest_report.txt","EXPERIMENT_AUDIT.md","EXPERIMENT_AUDIT.json"):
        shutil.copy2(Path("results/audit")/name,r/name)
    for file in (a/"figures/figure_manifest.json",a/"analysis_manifest.json",Path("results/formal/locked_protocol.json")):
        shutil.copy2(file,r/file.name)
    for p in Path("data/splits/formal").glob("*"):
        shutil.copy2(p,r/p.name)
    archive=dest/"04_results/raw_evidence.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as arc:
        for base in ("results/formal","checkpoints/formal","data/splits/formal","results/solver_diagnostics","logs"):
            for path in Path(base).rglob("*"):
                if path.is_file() and "analysis" not in path.parts:arc.write(path,path.as_posix())
    with zipfile.ZipFile(archive) as arc:assert arc.testzip() is None
    result=dict(status="PASS",figures=len(images),slides=len(ppt.slides),tables=len(doc.tables),replayed_predictions=proof["classification_decisions"],source_archive_verified=True,raw_evidence_size=archive.stat().st_size,description="All chart hashes checked in both Office documents. Each figure-specific finding matched regenerated text, speaker notes, slide text, Markdown and Word. No layout rendering check.")
    write_json(r/"presentation_audit.json",result)
    write_json(r/"deliverables_manifest.json",dict(profile="formal",audit_status=audit["status"],files={str(p):file_hash(p) for p in dest.rglob("*") if p.is_file() and "smoke" not in p.parts and p.name!="deliverables_manifest.json"}))
    with zipfile.ZipFile("Final_Project_Submission.zip","w",zipfile.ZIP_DEFLATED,compresslevel=2) as arc:
        for p in dest.rglob("*"):
            if p.is_file() and "smoke" not in p.parts:arc.write(p,p.as_posix(),compress_type=zipfile.ZIP_STORED if p.suffix==".zip" else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile("Final_Project_Submission.zip") as arc:assert arc.testzip() is None
    print(result)

if __name__=="__main__":check_package()
