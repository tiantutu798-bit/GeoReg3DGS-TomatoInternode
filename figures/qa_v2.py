"""Run automated PDF typography (>=5 pt) and geometry collision QA on a V2 figure."""
import os
import json
import subprocess
import sys
from pathlib import Path

AUDIT_PY = os.environ.get("AUDIT_PYTHON", sys.executable)
SCRIPTS = Path(os.environ.get("AUDIT_SCRIPTS_DIR", str(Path(__file__).resolve().parent / "audit_scripts")))


def run_qa(pdf_path: str):
    pdf = Path(pdf_path).resolve()
    out_dir = pdf.parent
    col_json = out_dir / f"{pdf.stem}.collision.json"
    print(f"=== QA Audit: {pdf.name} ===")

    r1 = subprocess.run(
        [AUDIT_PY, str(SCRIPTS / "audit_pdf_text.py"), str(pdf), "--min-pt", "5", "--json"],
        capture_output=True, text=True
    )
    if r1.stdout.strip():
        try:
            d1 = json.loads(r1.stdout)
            print(f"[PDF Text] verdict={d1.get('verdict')} min_pt={d1.get('min_font_size_pt')} runs={d1.get('text_runs')} fails={len(d1.get('violations', []))}")
            for v in d1.get("violations", [])[:8]:
                print("  TEXT-FLOOR:", v)
        except Exception:
            print("[PDF Text raw]", r1.stdout[:400])
    else:
        print("[PDF Text err]", r1.stderr[:300])

    r2 = subprocess.run(
        [AUDIT_PY, str(SCRIPTS / "audit_figure_collisions.py"), str(pdf), "--json-out", str(col_json)],
        capture_output=True, text=True
    )
    if col_json.exists():
        d2 = json.loads(col_json.read_text())
        summary = d2.get("summary", d2)
        print(f"[Collisions] verdict={d2.get('verdict')} summary={summary if isinstance(summary, dict) else ''}")
        findings = d2.get("findings", [])
        fails = [f for f in findings if f.get("severity") == "FAIL"]
        warns = [f for f in findings if f.get("severity") == "WARN"]
        print(f"  FAIL={len(fails)} WARN={len(warns)}")
        for f in fails[:10]:
            print("  FAIL:", f.get("kind"), f.get("texts") or f.get("text"), f.get("detail", ""))
        for w in warns[:8]:
            print("  WARN:", w.get("kind"), w.get("texts") or w.get("text"))
    else:
        print("[Collisions out]", r2.stdout[:400], r2.stderr[:300])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run_qa(p)
