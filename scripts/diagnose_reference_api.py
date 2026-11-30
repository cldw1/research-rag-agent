"""Check DeepSeek access/balance and optionally replay one failed request.

Default mode reads the local error only. --execute makes account/model GETs;
--probe-failed additionally sends at most one recorded generation request.
API keys and raw provider error bodies never enter the report.
"""

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.multi_agent import read, write
from src.evaluation.quality_upgrade import CachedProvider
from src.llm.provider import ModelConfig, ModelError, OpenAICompatibleProvider, api_status_error, check_public_target
from src.storage.artifacts import fingerprint


def failed_request(run):
    candidates = []
    for path in run.rglob('model_io/**/*.json'):
        if len(path.stem) != 64:
            continue
        row = read(path)
        if row.get('status') == 'unknown' and row.get('error_code') == 'provider_error':
            if fingerprint(row['request']) != row['request_sha256'] or path.stem != row['request_sha256']:
                raise ValueError('Failed request fingerprint mismatch')
            candidates.append((path, row))
    return max(candidates, key=lambda item: item[0].stat().st_mtime) if candidates else (None, None)


def make_client(config, key, environment_proxy):
    from openai import OpenAI, DefaultHttpxClient
    return OpenAI(api_key=key, base_url=config.base_url, timeout=30, max_retries=0,
                  http_client=DefaultHttpxClient(trust_env=environment_proxy, follow_redirects=False))


def diagnose(config, key, directory, *, environment_proxy=False, request=None):
    from openai import APIStatusError, APIConnectionError, APITimeoutError
    report = {'status': 'blocked', 'model': config.model, 'checks': {}, 'generation_probe': 'not_requested'}
    client = None
    try:
        if not key:
            raise ModelError('missing_key', '请配置 DEEPSEEK_API_KEY')
        check_public_target(config.base_url)
        report['checks']['dns'] = 'passed'
        client = make_client(config, key, environment_proxy)
        balance = client.get('/user/balance', cast_to=dict)
        if type(balance.get('is_available')) is not bool:
            raise ModelError('invalid_response', '余额接口未返回有效的 is_available 状态')
        report['checks']['account_available'] = balance['is_available']
        if not balance['is_available']:
            report.update(error_code='insufficient_balance', message='账户当前没有可用于 API 调用的余额')
            return report
        models = client.models.list()
        report['checks']['model_available'] = config.model in {item.id for item in models.data}
        if not report['checks']['model_available']:
            report.update(error_code='model_unavailable', message='当前账号的模型列表中没有目标模型')
            return report
        if request is not None:
            events = []
            provider = OpenAICompatibleProvider(config, key, client=client)
            cached = CachedProvider(provider, directory / 'model_io', events=events)
            report['generation_probe'] = 'started'
            response = cached.complete(request['messages'], **request['options'])
            report['generation_probe'] = 'completed'
            report['probe_usage'] = response.usage
            report['probe_finish_reason'] = response.finish_reason
        report.update(status='ready', message='账号和模型访问检查通过' if request is None else '原失败请求已成功返回')
    except APIStatusError as exc:
        error = api_status_error(exc)
        report.update(error_code=error.code, http_status=error.http_status, message=str(error))
    except ModelError as exc:
        report.update(error_code=exc.code, http_status=exc.http_status, message=str(exc))
    except APITimeoutError:
        report.update(error_code='model_timeout', message='模型服务连接超时')
    except APIConnectionError:
        report.update(error_code='model_connection', message='无法连接模型服务')
    finally:
        if client is not None:
            client.close()
    if report['generation_probe'] == 'started':
        report['generation_probe'] = 'failed'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--environment-proxy', action='store_true')
    parser.add_argument('--probe-failed', action='store_true')
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.probe_failed and not args.execute:
        parser.error('--probe-failed requires --execute')
    source = args.run or Path(read(ROOT / 'results/reference_main.json')['run'])
    path, row = failed_request(source)
    print('原运行：' + str(source), flush=True)
    if path:
        print('中断位置：' + str(path.parent.relative_to(source)), flush=True)
        print('已记录 HTTP 状态：' + str(row.get('http_status') or '旧日志未保留'), flush=True)
    if not args.execute:
        print('仅读取了本地记录；添加 --execute 查询账号和模型状态。')
        return 0
    if args.probe_failed and row is None:
        print('没有找到可验证的失败请求，不发送生成请求。', file=sys.stderr)
        return 2
    config = ModelConfig(**row['request']['config']) if row else ModelConfig()
    if config.provider != 'deepseek':
        parser.error('This diagnostic only supports the official DeepSeek provider')
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env', override=False)
    directory = ROOT / 'data/reference_protocol/diagnostics' / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6])
    report = diagnose(config, os.getenv('DEEPSEEK_API_KEY', '').strip(), directory,
                      environment_proxy=args.environment_proxy,
                      request=row['request'] if args.probe_failed else None)
    report.update(source_run=str(source), failed_request_sha256=row['request_sha256'] if row else None)
    write(directory / 'report.json', report)
    write(ROOT / 'results/reference_api_diagnostic.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report['status'] == 'ready' else 2


if __name__ == '__main__':
    raise SystemExit(main())
