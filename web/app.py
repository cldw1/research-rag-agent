"""Loopback ASGI API over the existing RAG application, without another AI stack.

Route/CSRF/SSE integration follows the authorized upstream workspace design.
See THIRD_PARTY_NOTICES.md. Domain services remain in src/.
"""

import json
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from src.ingestion.parsers import ParseOptions
from src.ingestion.structured_chunker import ChunkConfig
from src.llm.provider import ModelError
from src.storage.artifacts import StorageError, safe_path
from src.storage.database import catalog_version, upgrade_chat_schema, upgrade_multidoc_schema
from src.storage.document_store import default_data_root
from web.streaming import job_events
from web.workspace import Workspace


STATIC = Path(__file__).parent / 'static'


def create_app(root=None, *, embedding_loader=None, provider_factory=None):
    workspace = Workspace(root or default_data_root(), embedding_loader=embedding_loader, provider_factory=provider_factory)

    @asynccontextmanager
    async def lifespan(app):
        yield
        workspace.close()

    async def guard(request, call_next):
        if request.method not in {'GET','HEAD','OPTIONS'}:
            origin = request.headers.get('origin')
            if request.headers.get('x-research-workspace')!='workspace' or (origin and urlsplit(origin).netloc!=request.headers.get('host')):
                return JSONResponse({'detail':'请从本地科研工作台提交请求。'},status_code=403)
            length = request.headers.get('content-length')
            if length and (not length.isdigit() or int(length)>21*1024*1024):
                return JSONResponse({'detail':'单次上传不能超过 20 MB。'},status_code=413)
        browser = request.cookies.get('research_workspace')
        if not browser or not re.fullmatch('[A-Za-z0-9_-]{32,80}',browser):
            browser = secrets.token_urlsafe(32)
        request.state.browser = browser
        response = await call_next(request)
        response.set_cookie('research_workspace',browser,httponly=True,samesite='strict')
        response.headers.update({'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Cache-Control':'no-store',
            'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'"})
        return response

    async def problem(request,exc):
        if isinstance(exc,KeyError):return JSONResponse({'detail':'未找到对应记录。'},status_code=404)
        if isinstance(exc,(StorageError,ModelError)):
            code=exc.code
            status=404 if code in ('document_not_found','conversation_not_found') else 409
            return JSONResponse({'detail':str(exc),'code':code},status_code=status)
        return JSONResponse({'detail':'参数不完整或格式无效，请检查输入后重试。'},status_code=422)

    async def body(request):
        # Bound JSON independently of multipart upload limits.
        raw=await request.body()
        if len(raw)>1024*1024:raise ValueError('请求内容过长')
        data=json.loads(raw or '{}')
        if not isinstance(data,dict):raise ValueError('参数应为对象')
        return data

    def active_jobs(cid):
        return [j for j in workspace.store.jobs(cid) if j['status'] in ('queued','running')]

    async def home(request):
        return FileResponse(STATIC/'index.html')

    async def status(request):
        papers=workspace.papers()
        settings=workspace.settings(request.state.browser)
        indexed=sum(p['index_compatible'] for p in papers)
        return JSONResponse({'model':settings['config'].model,'api_key_ready':bool(settings['key']),
            'paper_count':len(papers),'indexed_count':indexed,'chunk_count':sum(p['chunk_count'] for p in papers),
            'corpus_status':'ready' if indexed else 'missing','schema_version':catalog_version(workspace.documents.engine)})

    async def settings(request):
        if request.method=='GET':return JSONResponse(workspace.public_settings(request.state.browser))
        return JSONResponse(workspace.configure(request.state.browser,await body(request)))

    async def sessions(request):
        if request.method=='GET':
            return JSONResponse(workspace.conversations.list() if catalog_version(workspace.documents.engine)>=2 else [])
        data=await body(request)
        ids=data.get('document_ids')
        if data.get('all_documents') is True:
            ids=[p['id'] for p in workspace.papers() if p['index_compatible']]
        if not ids:raise ValueError('请先选择已建立索引的文献')
        workspace.require_retrieval_scope(ids)
        cid=workspace.conversations.create(ids,workspace.settings(request.state.browser)['config'],title=data.get('title','新会话'))
        return JSONResponse(workspace.conversations.details(cid),status_code=201)

    async def session(request):
        cid=request.path_params['cid']
        if request.method=='GET':return JSONResponse(workspace.session(cid))
        if active_jobs(cid):return JSONResponse({'detail':'请先停止或等待当前生成完成。'},status_code=409)
        if request.method=='DELETE':
            workspace.conversations.delete(cid)
            return JSONResponse({'deleted':True})
        workspace.conversations.rename(cid,(await body(request)).get('title'))
        return JSONResponse(workspace.conversations.details(cid))

    async def export(request):
        return Response(workspace.conversations.export_markdown(request.path_params['cid']),media_type='text/markdown',
                        headers={'Content-Disposition':'attachment; filename="research_conversation.md"'})

    async def session_documents(request):
        cid=request.path_params['cid']
        data=await body(request)
        ids=data.get('document_ids')
        if data.get('all_documents') is True:
            ids=[p['id'] for p in workspace.papers() if p['index_compatible']]
        with workspace.lock:
            if active_jobs(cid):
                return JSONResponse({'detail':'请先停止或等待当前生成完成。'},status_code=409)
            workspace.require_retrieval_scope(ids)
            return JSONResponse(workspace.conversations.update_documents(cid,ids))

    async def message(request):
        cid=request.path_params['cid']
        details=workspace.conversations.details(cid,require_active=True)
        workspace.require_retrieval_scope([d['document_id'] for d in details['documents']])
        data=await body(request)
        question=data.get('question')
        if not isinstance(question,str) or not question.strip() or len(question)>8000:raise ValueError('请输入 1–8000 字符的问题')
        if data.get('online_enabled'):raise ValueError('此工作台使用所选本地文献')
        setting=workspace.settings(request.state.browser)
        if not setting['key'] and provider_factory is None:
            return JSONResponse({'detail':'请在模型设置中填写 API Key。'},status_code=409)
        # Persistent job payload contains no credential, SDK client or provider object.
        resume = data.get('resume_run_id')
        if resume is not None and (not isinstance(resume,str) or not re.fullmatch(r'[a-f0-9]{32}',resume)):
            raise ValueError('Invalid checkpoint identifier')
        retry_unknown = data.get('retry_unknown',False)
        if type(retry_unknown) is not bool:
            raise ValueError('Invalid retry switch')
        return JSONResponse(workspace.submit('chat',{'question':question.strip(),'resume_run_id':resume,
            'retry_unknown':retry_unknown},session_id=cid,setting=dict(setting)),status_code=202)

    async def job(request):return JSONResponse(workspace.public_job(request.path_params['jid']))

    async def stop(request):
        jid=request.path_params['jid']
        workspace.store.get(jid)
        token=workspace.tokens.get(jid)
        if token:token.cancel()
        return JSONResponse({'stopped':bool(token)})

    async def events(request):
        jid=request.path_params['jid'];workspace.store.get(jid)
        live=workspace.live_jobs.get(jid)
        return StreamingResponse(job_events(request,live,lambda:workspace.public_job(jid)),media_type='text/event-stream',
                                 headers={'X-Accel-Buffering':'no'})

    async def jobs(request):
        return JSONResponse([workspace.public_job(j['id']) for j in workspace.store.jobs()])

    async def papers(request):
        if request.method=='GET':return JSONResponse(workspace.papers(request.query_params.get('deleted')=='1'))
        temporary=None
        try:
            async with request.form(max_files=1,max_fields=2,max_part_size=21*1024*1024) as form:
                file=form.get('file')
                if file is None or not hasattr(file,'read'):raise ValueError('请选择文件')
                name=re.split(r'[\\/]',file.filename or '')[-1]
                if Path(name).suffix.lower() not in ('.pdf','.docx','.md','.txt'):raise ValueError('不支持的文档类型')
                options=json.loads(form.get('parse_options') or '{}')
                parsed=ParseOptions(**options)
                temporary='.pending_uploads/'+secrets.token_hex(16)
                path=safe_path(workspace.root,temporary);path.parent.mkdir(parents=True,exist_ok=True)
                size=0
                with path.open('xb') as output:
                    while chunk:=await file.read(1024*1024):
                        size+=len(chunk)
                        if size>parsed.max_bytes:raise ValueError('文件超过 20 MB')
                        output.write(chunk)
                if size==0:raise ValueError('文件内容为空')
                value=workspace.submit('import',{'temporary':temporary,'filename':name,'parse_options':options})
                temporary=None
                return JSONResponse(value,status_code=202)
        finally:
            workspace._cleanup(temporary)

    async def batch(request):
        data=await body(request);ids=data.get('document_ids');action=data.get('action')
        records=workspace.selected(ids,include_deleted=action=='restore')
        if action not in ('delete','restore'):raise ValueError('未知文档操作')
        for row in records:
            (workspace.documents.restore_document if action=='restore' else workspace.documents.delete_document)(row['id'])
        return JSONResponse({'updated':len(records)})

    async def metadata(request):
        did=request.path_params['did'];workspace.selected([did])
        data=await body(request);workspace.store.set_metadata(did,data.get('title'),data.get('tags',[]))
        return JSONResponse(workspace.selected([did])[0])

    async def reparse(request):
        did=request.path_params['did'];record=workspace.selected([did])[0]
        data=await body(request);options=data.get('parse_options',{});ParseOptions(**options)
        return JSONResponse(workspace.submit('reparse',{'document_id':did,'filename':record['filename'],
                            'parse_options':options}),status_code=202)

    async def chunks(request):
        from sqlalchemy.orm import Session
        from sqlalchemy import select
        from src.storage.models import ChunkRecord
        record=workspace.selected([request.path_params['did']])[0]
        if not record['index_id']:raise ValueError('请先建立索引后查看保存的分块')
        start=int(request.query_params.get('start','0'))
        if start<0:raise ValueError('分块偏移无效')
        with Session(workspace.documents.engine) as db:
            rows=list(db.scalars(select(ChunkRecord).where(ChunkRecord.index_id==record['index_id'])
                      .order_by(ChunkRecord.ordinal).offset(start).limit(10)))
            return JSONResponse({'index_id':record['index_id'],'total':record['chunk_count'],'start':start,
                                'chunks':[r.data for r in rows]})

    async def index(request):
        data=await body(request)
        ids=data.get('document_ids')
        if ids is None:
            ids=[p['id'] for p in workspace.papers() if not p['index_compatible'] and p['parse_id']]
        workspace.selected(ids)
        config=data.get('chunk_config',{});ChunkConfig(**config)
        if not isinstance(data.get('force',False),bool):raise ValueError('重建开关无效')
        return JSONResponse(workspace.submit('index',{'document_ids':ids,'chunk_config':config,'force':data.get('force',False),
                             'retrieval':workspace.retrieval_profile.to_dict()}),status_code=202)

    async def reader(request):
        q=request.query_params
        return JSONResponse(await run_in_threadpool(workspace.reader.pages,request.path_params['did'],page=int(q.get('page','1')),
                            limit=int(q.get('limit','4')),index_id=q.get('index_id')))

    async def page_image(request):
        return Response(await run_in_threadpool(workspace.reader.image,request.path_params['did'],int(request.path_params['number'])),media_type='image/png')

    async def original(request):
        raw,name,kind=workspace.documents.read_original(request.path_params['did'])
        return Response(raw,media_type='application/pdf' if kind=='pdf' else 'application/octet-stream',
                        headers={'Content-Disposition':"attachment; filename*=UTF-8''"+quote(name,safe='')})

    async def reference(request):
        return JSONResponse(await run_in_threadpool(workspace.reference,request.path_params['cid'],int(request.path_params['number'])))

    async def search(request):
        data=await body(request);ids=data.get('document_ids');workspace.selected(ids,indexed=True)
        query=data.get('query');method=data.get('method','hybrid');top=int(data.get('top_k',5))
        if not isinstance(query,str) or not query.strip() or len(query)>2000 or not 1<=top<=20:raise ValueError('检索参数无效')
        if method not in ('hybrid','bm25','dense'):raise ValueError('检索方法无效')
        extra={'lexical_query':data['lexical_query']} if data.get('lexical_query') else {}
        def retrieve():
            from src.retrieval.session import RetrievalSession
            retriever=workspace.retriever(ids)
            result=RetrievalSession(retriever).search(query,retriever.paper_id,top_k=top,method=method,**extra)
            retriever.get_paper_data(retriever.paper_id)  # Recheck concurrent deletion/rebuild.
            return result
        rows=await run_in_threadpool(retrieve)
        names={p['id']:p['title'] for p in workspace.papers()}
        return JSONResponse({'results':[{'document_id':r['paper_id'],'title':names[r['paper_id']],
            'text':r['text'],'section':r.get('section_name',''),'page_number':r.get('page_number'),
            'chunk_id':r['chunk_id'],'rank':r['rank'],'bm25_rank':r.get('bm25_rank'),'dense_rank':r.get('dense_rank'),
            'score':r['rrf_score']} for r in rows], 'method':method,'query':query,'lexical_query':extra.get('lexical_query',query)})

    async def enable_chat(request):
        data=await body(request)
        if data.get('confirm_backup') is not True:raise ValueError('请先确认完整备份')
        if catalog_version(workspace.documents.engine)==1:upgrade_chat_schema(workspace.documents)
        if catalog_version(workspace.documents.engine)==2:upgrade_multidoc_schema(workspace.documents)
        return JSONResponse({'schema_version':catalog_version(workspace.documents.engine)})

    routes=[Route('/',home),Route('/api/status',status),Route('/api/settings',settings,methods=['GET','POST']),
        Route('/api/sessions',sessions,methods=['GET','POST']),Route('/api/sessions/{cid}',session,methods=['GET','PATCH','DELETE']),
        Route('/api/sessions/{cid}/export',export),Route('/api/sessions/{cid}/messages',message,methods=['POST']),
        Route('/api/sessions/{cid}/documents',session_documents,methods=['PATCH']),
        Route('/api/sessions/{cid}/references/{number:int}',reference),Route('/api/jobs/{jid}',job),
        Route('/api/jobs/{jid}/events',events),Route('/api/jobs/{jid}/stop',stop,methods=['POST']),
        Route('/api/library/jobs',jobs),Route('/api/library/index',index,methods=['POST']),
        Route('/api/library/batch',batch,methods=['POST']),Route('/api/library/enable-chat',enable_chat,methods=['POST']),
        Route('/api/papers',papers,methods=['GET','POST']),Route('/api/papers/{did}/metadata',metadata,methods=['PATCH']),
        Route('/api/papers/{did}/reparse',reparse,methods=['POST']),Route('/api/papers/{did}/chunks',chunks),
        Route('/api/papers/{did}/reader',reader),Route('/api/papers/{did}/original',original),
        Route('/api/papers/{did}/pages/{number:int}.png',page_image),Route('/api/search',search,methods=['POST']),
        Mount('/assets',StaticFiles(directory=STATIC),name='assets')]
    app=Starlette(routes=routes,lifespan=lifespan,max_body_size=21*1024*1024,middleware=[
        Middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver']),
        Middleware(BaseHTTPMiddleware,dispatch=guard)],exception_handlers={
            KeyError:problem,ValueError:problem,TypeError:problem})
    app.state.workspace=workspace
    return app
