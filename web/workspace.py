"""Adapter onto existing document, retrieval, provider and chat services."""

import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import RLock

from sqlalchemy import select

from src.chat_service import ResearchChatService
from src.ingestion.document import DocumentParseError
from src.ingestion.parsers import ParseOptions
from src.ingestion.structured_chunker import ChunkConfig
from src.llm.control import CancellationToken, GenerationCancelled
from src.llm.factory import CATALOG, create_provider
from src.llm.provider import ModelConfig, ModelError
from src.storage.artifacts import StorageError, safe_path
from src.storage.conversations import ConversationStore
from src.storage.database import catalog_version, write_session
from src.storage.document_store import LocalDocumentStore
from src.storage.models import ConversationTurn, ConversationRecord
from src.retrieval.evidence_retry import EvidenceRetryPolicy
from src.retrieval.profiles import RetrievalProfile, PRESETS, resolve_device, device_status
from src.embedding import MODEL_NAME, MULTILINGUAL_MODEL, EMBEDDING_MODELS
from web.reader import DocumentReader
from web.presentation import answer_html, usage_summary, readable_trace, session_metrics
from web.store import WorkspaceStore
from web.streaming import LiveJob
from web.ownership import WorkspaceOwnership


class Workspace:
    def __init__(self, root, *, embedding_loader=None, provider_factory=None):
        self.documents = LocalDocumentStore(root)
        self.root = self.documents.root
        try:
            self.ownership = WorkspaceOwnership(self.root)
        except Exception:
            self.documents.close()
            raise
        self.store = WorkspaceStore(self.root)
        self.reader = DocumentReader(self.documents)
        self.embedding_loader, self.provider_factory = embedding_loader, provider_factory or create_provider
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='research-workspace')
        self.lock, self.resources_lock = RLock(), RLock()
        self.live_jobs, self.tokens, self.credentials = {}, {}, OrderedDict()
        self.futures, self.cache, self.resources = {}, OrderedDict(), None
        self.resource_key = None
        self.injected_embedding_loader = embedding_loader is not None
        saved = self.store.preference('retrieval_profile')
        configured = os.getenv('RAG_EMBEDDING_MODEL')
        existing = {p['embedding_model'] for p in self.documents.list_documents() if p['index_id']}
        default = (RetrievalProfile(configured) if configured in EMBEDDING_MODELS else
                   PRESETS['quality'] if not existing and not self.injected_embedding_loader else
                   RetrievalProfile(MULTILINGUAL_MODEL) if existing == {MULTILINGUAL_MODEL} else RetrievalProfile())
        try:
            self.retrieval_profile = RetrievalProfile(**saved) if saved else default
        except (ValueError, TypeError):
            self.retrieval_profile = default
        if not saved:
            self.store.set_preference('retrieval_profile',self.retrieval_profile.to_dict())
        self._recover()

    @property
    def conversations(self):
        return ConversationStore(self.documents)

    def _recover(self):
        # Recover only this workspace's requests; leave other app processes alone.
        jobs = self.store.recover()
        if catalog_version(self.documents.engine) >= 2:
            with write_session(self.documents.engine) as db:
                for job in jobs:
                    if job['kind'] != 'chat':
                        continue
                    turn = db.scalar(select(ConversationTurn).where(ConversationTurn.request_id == job['id'],
                                     ConversationTurn.conversation_id == job['session_id']))
                    if turn and turn.status == 'running':
                        turn.status, turn.error_code = 'interrupted', 'workspace_restarted'
                        conversation = db.get(ConversationRecord, job['session_id'])
                        if conversation.active_turn_id == turn.id:
                            conversation.active_turn_id = None
        for job in jobs:
            self._cleanup(job['input'].get('temporary'))

    def close(self):
        for token in list(self.tokens.values()):
            token.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.credentials.clear()
        self.cache.clear()
        self.documents.close()
        self.ownership.close()

    def settings(self, browser):
        with self.lock:
            setting = self.credentials.get(browser)
            if setting:
                self.credentials.move_to_end(browser)
                return {**setting, 'retrieval': self.retrieval_profile.to_dict(), 'rerank':self.retrieval_profile.rerank}
        preset = CATALOG['DeepSeek']
        key = os.getenv(preset['key_env'], '')
        if key == 'your_deepseek_api_key_here':
            key = ''
        return {'config': ModelConfig(stream=True), 'key': key, 'retry': False,
                'grounded': False, 'evidence_order': 'rrf', 'agent_mode': 'auto', 'memory': True,
                'claim_audit': True, 'rerank': self.retrieval_profile.rerank, 'retrieval':self.retrieval_profile.to_dict()}

    def configure(self, browser, body):
        allowed = {'provider_name','model','base_url','api_key','temperature','max_output_tokens',
                   'context_window','stream','supports_tools','retry','grounded','evidence_order','clear_key','agent_mode','memory',
                   'claim_audit','rerank','retrieval'}
        if set(body)-allowed:
            raise ValueError('模型设置包含未知字段')
        preset = CATALOG.get(body.get('provider_name','DeepSeek'))
        if not preset:
            raise ValueError('请选择支持的供应商')
        old = self.settings(browser)
        retrieval = self.retrieval_profile
        if 'retrieval' in body:
            if not isinstance(body['retrieval'],dict):raise ValueError('Invalid retrieval configuration')
            retrieval=RetrievalProfile(**body['retrieval'])
            resolve_device(retrieval.device)
        elif 'rerank' in body:
            retrieval=RetrievalProfile(**{**retrieval.to_dict(),'rerank':body['rerank']})
        for name in ('stream','supports_tools','retry','grounded','clear_key','memory','claim_audit','rerank'):
            if name in body and not isinstance(body[name], bool):
                raise ValueError('开关参数应为布尔值')
        config = ModelConfig(provider=preset['provider'], model=body.get('model') or preset['model'],
                             base_url=body.get('base_url') or preset['base_url'],
                             temperature=float(body.get('temperature',0.2)),
                             max_output_tokens=int(body.get('max_output_tokens',1500)),
                             context_window=int(body.get('context_window',32768)), stream=body.get('stream',True),
                             supports_tools=body.get('supports_tools',preset['provider']!='openai_compatible'))
        mode = body.get('evidence_order','rrf')
        if mode not in ('rrf','bm25_first','dense_first'):
            raise ValueError('检索顺序无效')
        agent_mode = body.get('agent_mode', old.get('agent_mode', 'auto'))
        if agent_mode not in ('single', 'auto', 'multi'):
            raise ValueError('Invalid agent mode')
        supplied = body.get('api_key')
        if supplied is not None and (not isinstance(supplied,str) or len(supplied)>8192):
            raise ValueError('API Key 格式无效')
        same = (config.provider,config.base_url)==(old['config'].provider,old['config'].base_url)
        key = (supplied or (old['key'] if same else '') or (os.getenv(preset['key_env'],'') if preset['key_env'] else ''))
        if body.get('clear_key'):
            key = ''
        if key == 'your_deepseek_api_key_here':
            key = ''
        setting = {'config':config,'key':key,'retry':body.get('retry',False),
                   'grounded':body.get('grounded',False),'evidence_order':mode,'agent_mode':agent_mode,
                   'memory':body.get('memory',old.get('memory',True)),
                   'claim_audit':body.get('claim_audit',old.get('claim_audit',True)),
                   'rerank':body.get('rerank',old.get('rerank',False))}
        with self.lock:
            if retrieval != self.retrieval_profile:
                self.store.set_preference('retrieval_profile',retrieval.to_dict())
                self.retrieval_profile=retrieval
            self.credentials[browser] = setting
            while len(self.credentials)>128:
                self.credentials.popitem(last=False)
        return self.public_settings(browser)

    def public_settings(self,browser):
        setting = self.settings(browser)
        return {'config':setting['config'].to_dict(),'api_key_ready':bool(setting['key']),
                'retry':setting['retry'],'grounded':setting['grounded'],
                'evidence_order':setting['evidence_order'], 'agent_mode':setting.get('agent_mode','auto'),
                'memory':setting.get('memory',True), 'claim_audit':setting.get('claim_audit',True),
                'rerank':setting.get('rerank',False), 'providers':CATALOG,
                'retrieval':setting['retrieval'], 'retrieval_presets':{k:v.to_dict() for k,v in PRESETS.items()},
                'retrieval_devices':device_status(),
                'indexes_needing_rebuild':sum(p['indexed'] and not p['index_compatible'] for p in self.papers())}

    def papers(self, include_deleted=False):
        annotations = self.store.metadata()
        return [{**row, 'id':row['document_id'], 'title':annotations.get(row['document_id'],{}).get('title',row['filename']),
                 'tags':annotations.get(row['document_id'],{}).get('tags',[]), 'format':row['file_type'],
                 'indexed':bool(row['index_id']),
                 'index_compatible':bool(row['index_id']) and (self.injected_embedding_loader or row['embedding_model']==self.retrieval_profile.embedding_model),
                 'has_original':True, 'source':'', 'published':'','venue':''}
                for row in self.documents.list_documents(include_deleted=include_deleted)]

    def selected(self, ids, *, indexed=False, include_deleted=False):
        if not isinstance(ids,list) or not ids or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
            raise ValueError('请选择不同的文献，且至少选择一篇')
        catalog = {row['id']:row for row in self.papers(include_deleted)}
        if any(did not in catalog for did in ids):
            raise StorageError('document_not_found','部分文献不存在或已移出文档库')
        result = [catalog[did] for did in ids]
        if indexed and any(not row['indexed'] for row in result):
            raise StorageError('not_indexed','所选文献尚未全部建立索引')
        return result

    def embeddings(self, retrieval=None, *, allow_download=False):
        retrieval = retrieval or self.retrieval_profile
        device=resolve_device(retrieval.device)
        key=(retrieval.embedding_model,device)
        with self.resources_lock:
            if self.resources is None or self.resource_key!=key:
                self.cache.clear()
                self.resources=None
                if self.injected_embedding_loader:
                    self.resources=self.embedding_loader()
                else:
                    from src.embedding import load_embedding_resources
                    try:
                        self.resources=load_embedding_resources(model_name=retrieval.embedding_model,device=device,local_files_only=not allow_download)
                    except (OSError, RuntimeError) as exc:
                        raise StorageError('embedding_unavailable','检索模型未就绪，请检查本地模型缓存及运行设备，或先执行模型准备脚本。') from exc
                self.resource_key=key
            return self.resources

    def require_retrieval_scope(self, ids, retrieval=None):
        retrieval=retrieval or self.retrieval_profile
        if not isinstance(ids,list) or not ids or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
            raise StorageError('invalid_document_selection','请至少选择一篇不同的已索引文献')
        records=self.selected(ids,indexed=True)
        if not self.injected_embedding_loader and any(r['embedding_model']!=retrieval.embedding_model for r in records):
            raise StorageError('model_mismatch','所选论文的索引与当前 Embedding 模型不匹配，请在论文库重建索引或切回原模型。')
        return records

    def retriever(self, ids, order='rrf', retrieval=None):
        retrieval=retrieval or self.retrieval_profile
        records = self.require_retrieval_scope(ids,retrieval)
        signature = (tuple((r['id'],r['index_id']) for r in records),order if len(ids)>1 else 'rrf',retrieval.embedding_model,resolve_device(retrieval.device))
        with self.resources_lock:
            if signature in self.cache:
                value = self.cache.pop(signature)
                for row in records:
                    self.documents.assert_active(row['id'],row['index_id'])
                self.cache[signature] = value
                return value
            model,_,profile = self.embeddings(retrieval)
            value = self.documents.load_scoped_retriever(ids,model,profile,evidence_order=signature[1])
            self.cache[signature] = value
            while len(self.cache)>4 or (len(self.cache)>1 and sum(len(r.chunks) for r in self.cache.values())>50000):
                self.cache.popitem(last=False)
            return value

    def _cleanup(self, temporary):
        if temporary and temporary.startswith('.pending_uploads/'):
            safe_path(self.root,temporary).unlink(missing_ok=True)

    def submit(self, kind, payload, *, session_id=None, setting=None):
        with self.lock:
            jid = self.store.add(kind,payload,session_id)
            self.live_jobs[jid] = LiveJob()
            self.tokens[jid] = CancellationToken()
            self.futures[jid] = self.executor.submit(self._run,jid,kind,payload,session_id,setting)
        return self.public_job(jid)

    def public_job(self,jid):
        job=self.store.get(jid)
        visible={k:v for k,v in job.items() if k!='input'}
        visible['filename']=job['input'].get('filename','')
        visible['document_id']=job['input'].get('document_id') or (job['result'] or {}).get('document_id')
        return visible

    def _run(self,jid,kind,payload,cid,setting):
        live, token = self.live_jobs[jid], self.tokens[jid]
        started = time.monotonic()
        def progress(message):
            live.publish({'type':'progress','message':message})
        try:
            self.store.update(jid,'running')
            token.check()
            if kind=='chat':
                details = self.conversations.details(cid,require_active=True)
                progress('正在识别研究问题')
                retrieval=RetrievalProfile(**setting.get('retrieval',self.retrieval_profile.to_dict()))
                def load_source():
                    progress('正在加载已选文献的持久化索引')
                    return self.retriever([d['document_id'] for d in details['documents']],setting['evidence_order'],retrieval)
                provider = self.provider_factory(setting['config'],setting['key'])
                def callback(event):
                    label=event['kind']
                    if label=='agent_stage':
                        names={'plan':'分配论文任务','worker':'论文 Agent 取证','synthesize':'汇总原文证据',
                               'verify':'核验答案与引用','repair':'修订待核验答案', 'rewrite':'恢复改写结果',
                               'targeted_retrieval':'按证据缺口补检'}
                        progress(names.get(event['stage'],event['stage'])+' · '+event['status'])
                    if label=='rewrite_start':progress('正在补全检索提问')
                    if label=='text_delta':live.publish({'type':'answer_delta','text':event['text']})
                    elif label=='model_start':
                        live.publish({'type':'answer_start'});progress('模型正在组织回答')
                    elif label=='tool_start':
                        live.publish({'type':'answer_start'});progress('正在查询目录' if event['tool_name']=='get_paper_outline' else '正在检索原文证据')
                    elif label=='retry_start':progress('证据不足，正在补检')
                    elif label=='retry_end':live.publish({'type':'answer_replace','text':event['text']})
                    elif label=='context_compacted':progress('正在精简重复的引用定位信息，保留完整原文证据')
                try:
                    from src.agent.research_memory import MemoryPolicy
                    from src.agent.multi_runtime import MultiAgentPolicy
                    result = ResearchChatService(self.conversations).ask(cid,payload['question'],provider,None,jid,
                        adaptive_routing=True,retriever_factory=load_source,document_reading=True,
                        memory_policy=MemoryPolicy(enabled=setting.get('memory',True), selection='semantic-v3'),
                        multi_agent_policy=MultiAgentPolicy(verification_mode='claims-v1' if setting.get('claim_audit',True) else 'legacy'),
                        rerank_policy=retrieval.rerank_policy(resolve_device(retrieval.device)),
                        resume_run_id=payload.get('resume_run_id'), retry_unknown=payload.get('retry_unknown',False),
                        agent_mode=setting.get('agent_mode','auto'),
                        provider_factory=lambda: self.provider_factory(setting['config'],setting['key']),
                        cancellation=token,on_event=callback,answer_policy='grounded' if setting['grounded'] else 'legacy',
                        retry_policy=EvidenceRetryPolicy(enabled=setting['retry'],preserve_citations=True,balance_novel=True,
                            per_document_search=len(details['documents'])>1,
                            version='per-document-cited-evidence-v3' if len(details['documents'])>1 else 'cited-evidence-novel-balance-v2'))
                finally:
                    provider.close()
                progress('已保存回答和引用')
                self.store.update(jid,'completed',result={'duration_ms':round((time.monotonic()-started)*1000)})
            elif kind in ('import','reparse'):
                progress('正在保存并解析 '+payload['filename'])
                options = ParseOptions(**payload.get('parse_options',{}))
                if kind=='reparse':
                    result=self.documents.reparse(payload['document_id'],options,
                        progress=lambda done,total:progress(f'解析进度 {done}/{total}'))
                else:
                    result = self.documents.ingest(safe_path(self.root,payload['temporary']).read_bytes(),payload['filename'],options,
                        progress=lambda done,total:progress(f'解析进度 {done}/{total}'))
                self.store.update(jid,'completed',result={'document_id':result.document.document_id,
                    'message':('已复用已有文档' if result.reused else '原文与解析已保存')+'，可阅读原文或建立检索索引。'})
            elif kind=='index':
                reports=[]
                filenames={p['id']:p['filename'] for p in self.papers(include_deleted=True)}
                retrieval=RetrievalProfile(**payload.get('retrieval',self.retrieval_profile.to_dict()))
                model,counter,profile=self.embeddings(retrieval,allow_download=True)
                for i,did in enumerate(payload['document_ids'],1):
                    token.check();progress(f'正在构建索引 {i}/{len(payload["document_ids"])}')
                    try:
                        result=self.documents.build_index(did,model,profile,counter,ChunkConfig(**payload.get('chunk_config',{})),force=payload.get('force',False))
                        reports.append({'document_id':did,'filename':filenames.get(did,did),'status':'completed',
                                        'chunk_count':result.chunk_count,'reused':result.reused})
                    except (StorageError,DocumentParseError,ValueError) as exc:
                        reports.append({'document_id':did,'filename':filenames.get(did,did),'status':'error',
                                        'code':getattr(exc,'code','index_failed'),
                                        'message':str(exc) if isinstance(exc,(StorageError,DocumentParseError)) else '请检查分块预算和索引配置。'})
                count=sum(r['status']=='completed' for r in reports)
                self.store.update(jid,'completed' if count==len(reports) else 'error',result={'records':reports,
                    'message':f'索引完成 {count}/{len(reports)} 篇；未成功的文献保留已有版本。'})
            else:
                raise ValueError('未知任务类型')
        except GenerationCancelled:
            self.store.update(jid,'cancelled',error='已停止生成，未保存部分回答。')
        except Exception as exc:
            message = str(exc) if isinstance(exc,(StorageError,DocumentParseError,ModelError)) else '任务未完成，请检查模型、文件、网络和配置后重试。'
            from web.errors import turn_error
            code,_=turn_error(getattr(exc,'code',None),'failed')
            diagnostics={'error_code':code,'duration_ms':round((time.monotonic()-started)*1000)}
            budget=getattr(exc,'context_budget',None)
            if isinstance(budget,dict):
                diagnostics['context_budget']={k:v for k,v in budget.items() if k in ('input_estimate','input_budget') and type(v) is int and v>=0}
            self.store.update(jid,'error',error=message,result=diagnostics)
        finally:
            self._cleanup(payload.get('temporary'))
            live.finish()
            with self.lock:
                self.tokens.pop(jid,None)
                self.live_jobs.pop(jid,None)
                self.futures.pop(jid,None)

    def reference(self,cid,number):
        self.conversations.details(cid)
        source=next((s for s in self.conversations.sources(cid) if s['citation']==number),None)
        if source is None:
            raise KeyError(number)
        item=dict(source)
        # Citations store their own immutable index, not the next-turn scope.
        return self.reader.reference(item)

    def present_result(self,cid,result,seconds=0):
        sources={s['citation']:s for s in self.conversations.sources(cid)}
        names={r['id']:r for r in self.papers()}
        refs=[]
        for n in result.get('cited_numbers',[]):
            if n in result.get('invalid_citations',[]):continue
            source=sources.get(n)
            if not source:continue
            paper=names.get(source['paper_id'],{})
            refs.append({'number':n,'paper_id':source['paper_id'],'title':paper.get('title',source.get('title','')),
                         'source':'','published':'','venue':'','has_original':True,'pages':[], 'locations':[],
                         'reader_url':f'/api/sessions/{cid}/references/{n}', 'text':source['text'],
                         'section':source.get('section',''),'page_number':source.get('page_number')})
        return {'answer_html':answer_html(result['answer'],refs),'answer_text':result['answer'],
                'answer_status':result.get('multi_agent',{}).get('answer_status','unverified'),
                'reranking':[c['reranking'] for c in result.get('retrieval_settings',{}).get('body_searches',[]) if c.get('reranking')],
                'references':refs,'usage':usage_summary(result),'trace':readable_trace(result,seconds),
                'warnings':(['回答中的引用需要核对原文。'] if result.get('invalid_citations') or result.get('missing_citations') else [])}

    def session(self,cid):
        details=self.conversations.details(cid)
        history=self.conversations.history(cid)
        from src.storage.run_checkpoints import list_checkpoints
        resumable = list_checkpoints(self.root / 'agent_runs', cid)
        jobs=self.store.jobs(cid)
        from sqlalchemy.orm import Session
        with Session(self.documents.engine) as db:
            requests={row.id:row.request_id for row in db.scalars(select(ConversationTurn).where(ConversationTurn.conversation_id==cid))}
        represented=set(requests.values())
        by_job={j['id']:j for j in jobs}
        # The catalog is authoritative: include Streamlit history and avoid duplicates.
        turns=[]
        for row in history:
            from web.errors import turn_error
            code,message=turn_error(row.get('error_code'),row['status']) if row['status'] not in ('completed','running') else (None,None)
            job_result=by_job.get(requests.get(row['id']),{}).get('result') or {}
            turns.append({'id':row['id'],'question':row['question'],
                          'status':'completed' if row['status']=='completed' else 'error' if row['status']!='running' else 'running',
                          'external':row['status']=='running' and requests.get(row['id']) not in by_job,
                          'error':message,'error_code':code,
                          'error_details':job_result.get('context_budget') if code=='context_budget_exceeded' else None,
                          'result':self.present_result(cid,row['result'],
                              (by_job.get(requests.get(row['id']),{}).get('result') or {}).get('duration_ms',0)/1000)
                              if row['status']=='completed' else None})
        for job in jobs:
            if job['id'] not in represented and job['status'] not in ('queued','running'):
                turns.append({k:v for k,v in job.items() if k!='input'})
        active=[j for j in jobs if j['status'] in ('queued','running')]
        for job in active:
            # A submitted request can already have an uncommitted running catalog turn.
            if turns and turns[-1]['status']=='running':turns.pop()
            turns.append({k:v for k,v in job.items() if k!='input'})
        for turn in turns:
            turn['resume_run'] = next((r for r in resumable if r['turn_id']==turn['id']), None)
        return {**details,'turns':turns,'metrics':session_metrics(history),'resumable_runs':resumable}
