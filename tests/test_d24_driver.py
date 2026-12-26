from __future__ import annotations
from pathlib import Path
import gzip

import pytest

from scripts import d24_run as pipeline, d24_wire as wire
from us500.core import digest, save


def test_script_rejects_wrong_fit_path(monkeypatch,tmp_path):
    routes = []
    monkeypatch.setattr(pipeline.d24_resub,'run',lambda b,m:routes.append((m,'training-state')))
    monkeypatch.setattr(pipeline.core,'run',lambda b,m,s,j:routes.append((m,s)))
    pipeline.fit(tmp_path,'close','fit26',1)
    pipeline.fit(tmp_path,'open','fit26',1)
    pipeline.fit(tmp_path,'open','daily',1)
    assert routes==[('close','training-state'),('open','training-state'),('open','daily')]


def test_driver_reuse_and_integrity(monkeypatch,tmp_path):
    folder,job = tmp_path/'input',tmp_path/'work'
    day = folder/'day26'
    day.mkdir(parents=True)
    (day/'example').write_text('v1',encoding='utf-8')
    for item in ('quotes','rv','later'):
        (folder/item).mkdir()
        (folder/item/'value').write_text('raw',encoding='utf-8')
    monkeypatch.setattr(pipeline,'environment',lambda:{'python':'3.12'})
    monkeypatch.setattr(pipeline,'recipe_files',lambda root:{'example':digest(root/'example')})
    calls = []
    def build(inputs,base):
        save(base/'prepared.json',{'ok':True})
        calls.append('prepare')
    monkeypatch.setattr(pipeline,'prepare',build)
    pipeline.main(folder,job,until='prepare')
    pipeline.main(folder,job,until='prepare')
    assert calls==['prepare']
    (job/'prepared.json').write_text('tampered',encoding='utf-8')
    with pytest.raises(ValueError,match='HASH_MISMATCH'):
        pipeline.main(folder,job,until='prepare')
    (folder/'rv/value').write_text('v2',encoding='utf-8')
    with pytest.raises(ValueError,match='CHANGED_INPUT_OR_CODE'):
        pipeline.main(folder,job,until='prepare')
    with pytest.raises(ValueError,match='SEPARATE_WORKDIR'):
        pipeline.main(folder,folder/'other',until='prepare')


def test_driver_never_clobbers_unfinished_output(tmp_path):
    child = tmp_path/'current'
    child.mkdir()
    with pytest.raises(ValueError,match='INCOMPLETE_DIRECTORY'):
        pipeline.create_once(child,'ready.json',lambda d:None)
    def write(d):
        save(d/'ready.json',{'ready':True})
    dest = tmp_path/'new'
    pipeline.create_once(dest,'ready.json',write)
    assert (dest/'ready.json').is_file()
    pipeline.create_once(dest,'ready.json',lambda d:pytest.fail('already complete'))


def test_template_contains_no_external_downloads(tmp_path):
    file = tmp_path/'app.html'
    wire.render(gzip.compress(b'{}',mtime=0),file)
    s = file.read_text(encoding='utf-8')
    assert '@@PAYLOAD@@' not in s and '@@APPLICATION@@' not in s
    assert 'DecompressionStream' in s and 'crcTable' in s
    assert 'fetch(' not in s and '<script src' not in s and 'https://' not in s
    for target in ['metrics','rvIntervals','against','errTable','calendar','daysView',
                   'exact24','exactView','exactDaily','saveExact','saveExactDay']:
        assert s.count('id="'+target+'"')==1


def test_optional_cash_control_is_locked_as_a_pair(tmp_path):
    assert pipeline.cash_files(tmp_path)=={}
    p = tmp_path/'cash_control'
    p.mkdir()
    (p/'SPX_history.csv').write_text('index')
    with pytest.raises(ValueError,match='INCOMPLETE_CASH_CONTROL'):
        pipeline.cash_files(tmp_path)
    (p/'sp500_fred.csv').write_text('comparison')
    prior = pipeline.cash_files(tmp_path)
    assert len(prior)==2
    (p/'sp500_fred.csv').write_text('different data')
    assert pipeline.cash_files(tmp_path)!=prior
