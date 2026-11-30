import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from openai import APIStatusError

from scripts import diagnose_reference_api as diagnostic
from src.evaluation.multi_agent import read
from src.llm.provider import ModelConfig


@pytest.fixture
def client(monkeypatch):
    client=Mock()
    client.get.return_value={'is_available':True,'balance_infos':[{'private':'not in report'}]}
    client.models.list.return_value=SimpleNamespace(data=[SimpleNamespace(id=ModelConfig().model)])
    monkeypatch.setattr(diagnostic,'check_public_target',lambda *args:None)
    monkeypatch.setattr('src.llm.provider.check_public_target',lambda *args:None)
    monkeypatch.setattr(diagnostic,'make_client',lambda *args:client)
    return client


def test_empty_balance_stops_before_model_generation(client,tmp_path):
    client.get.return_value={'is_available':False}
    report=diagnostic.diagnose(ModelConfig(),'secret-key',tmp_path,request={'messages':[],'options':{}})
    assert report['error_code']=='insufficient_balance'
    client.models.list.assert_not_called()
    client.chat.completions.create.assert_not_called()
    client.close.assert_called_once()


def test_probe_reports_exact_http_status_and_keeps_unknown_ledger(client,tmp_path):
    private='secret-key-do-not-print'
    response=httpx.Response(400,request=httpx.Request('POST','https://api.deepseek.com/chat/completions'))
    client.chat.completions.create.side_effect=APIStatusError(private,response=response,body={'private':private})
    report=diagnostic.diagnose(ModelConfig(),private,tmp_path,
        request={'messages':[{'role':'user','content':'q'}],'options':{}})
    assert report['http_status']==400 and report['generation_probe']=='failed'
    assert private not in json.dumps(report) and 'not in report' not in json.dumps(report)
    records=list((tmp_path/'model_io').glob('*.json'))
    assert len(records)==1
    row=read(records[0])
    assert row['http_status']==400 and row['status']=='unknown'
    assert private not in json.dumps(row)
    assert client.chat.completions.create.call_count==1


def test_successful_probe_is_one_auditable_call(client,tmp_path):
    client.chat.completions.create.return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='OK',tool_calls=[]),finish_reason='stop')],
        usage=None)
    report=diagnostic.diagnose(ModelConfig(),'secret-key',tmp_path,
        request={'messages':[{'role':'user','content':'q'}],'options':{}})
    assert report['status']=='ready' and report['generation_probe']=='completed'
    assert client.chat.completions.create.call_count==1
    assert read(next((tmp_path/'model_io').glob('*.json')))['status']=='completed'


def test_account_check_alone_does_not_send_generation_request(client,tmp_path):
    report=diagnostic.diagnose(ModelConfig(),'secret-key',tmp_path)
    assert report['status']=='ready' and report['generation_probe']=='not_requested'
    client.chat.completions.create.assert_not_called()
