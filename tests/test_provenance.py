from src.analysis import verified_run
from src.utils import file_hash

def test_stale_changed_artifact_is_rejected(tmp_path):
    p=tmp_path/'evidence.txt';p.write_text('actual evidence')
    c={'config_hash':'locked','code_hash':'source'}
    record={'status':'COMPLETED','fingerprint':dict(c),'artifacts':{str(p):file_hash(p)}}
    assert verified_run(record,c)
    assert not verified_run(record,{**c,'code_hash':'different'})
    p.write_text('changed evidence');assert not verified_run(record,c)
    record['status']='FAILED';assert not verified_run(record,c)

def test_empty_analysis_cannot_publish_stale_tables(tmp_path,monkeypatch):
    from src.analysis import analyze
    from src.config import load_config
    from src.utils import read_json
    import pytest
    monkeypatch.chdir(tmp_path)
    folder=tmp_path/'results/formal/analysis'
    folder.mkdir(parents=True)
    (folder/'measured_results.csv').write_text('seed,accuracy\n42,1\n')
    with pytest.raises(RuntimeError,match='No verified evaluations'):
        analyze(load_local_config())
    assert read_json(folder/'analysis_manifest.json')['status']=='INVALID'

def load_local_config():
    return {'profile':'formal','matched':{'budgets':['E1','E2']},'dynamic':{'rounds':4}}
