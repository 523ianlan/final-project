"""Download source artifacts; record errors instead of fabricating availability."""
import hashlib, json
from pathlib import Path
import requests

SOURCES = {
 'paper2/paper.pdf': 'https://www.niclab.ac.cn/assets/pdf/2025-Dynamic%20Filter%20Pruning%20Via%20Unified%20Importance%20and%20Redundancy.pdf',
 'paper1/supplement.pdf': 'https://ars.els-cdn.com/content/image/1-s2.0-S0167865525001667-mmc1.pdf',
 'paper1/article.html': 'https://www.sciencedirect.com/science/article/pii/S0167865525001667',
}
if __name__ == '__main__':
    rows=[]
    for name,url in SOURCES.items():
        row={'url':url,'path':'references/'+name}
        try:
            r=requests.get(url,timeout=60); r.raise_for_status()
            p=Path(row['path']); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(r.content)
            row.update(status='downloaded',sha256=hashlib.sha256(r.content).hexdigest())
        except Exception as e: row.update(status='UNAVAILABLE',error=str(e))
        rows.append(row); print(row,flush=True)
    Path('references/download_manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
