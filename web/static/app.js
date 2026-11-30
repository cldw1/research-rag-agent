// Adapted with permission; see THIRD_PARTY_NOTICES.md.
const $ = (id) => document.getElementById(id);
let sessionId = localStorage.getItem('research-rag-session');
let papers = [];
let selectedIds = new Set();
let bulkIds = new Set();
let selectionInitialized = false;
let currentSessionDocuments = [];
let currentSessionSources = [];
let scopeSessionId = null;
let currentSettings = null;
let metadataPaper = null;
const libraryStreams = new Map();
let turns = [];
let activeView = 'chat';
let chatSignature = '';
let librarySignature = '';
let submitting = false;
let readerPaper = null;
let selectedPassage = '';
let readerRequest = 0;
let changingSession = true;
let conversationRequest = 0;
const liveStreams = new Map();
const liveSnapshots = new Map();
const welcome = $('conversation').innerHTML;
const pending = (job) => ['queued', 'running'].includes(job.status);
const statusNames = {ok: '完成', skipped: '跳过', degraded: '未完成', error: '失败'};
const tokenNumber = (value) => value == null ? '未返回' : value.toLocaleString('zh-CN');
const stageNames = {Guardrails: '理解问题范围', NLU: '整理问题', Reflect: '检查依据',
  Generate: '生成回答', Grounding: '核对论断', Memory: '压缩记忆'};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  svg.classList.add('icon');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '/assets/icons.svg#' + name);
  svg.append(use);
  return svg;
}
function notify(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}
async function api(path, options = {}) {
  const headers = {'X-Research-Workspace': 'workspace', ...options.headers};
  if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
  const response = await fetch(path, {...options, headers});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === 'string' ? data.detail : `请求失败（${response.status}）`);
  }
  return response.json();
}
function action(fn) {
  return async (...args) => {
    try { return await fn(...args); }
    catch (error) { notify(error.message); }
  };
}
function setView(view) {
  activeView = view;
  $('chat-view').hidden = view !== 'chat';
  $('library-view').hidden = view !== 'library';
  $('show-chat').classList.toggle('active', view === 'chat');
  $('show-library').classList.toggle('active', view === 'library');
  $('show-chat').setAttribute('aria-current', view === 'chat' ? 'page' : 'false');
  $('show-library').setAttribute('aria-current', view === 'library' ? 'page' : 'false');
  $('page-title').textContent = view === 'chat' ? '问答空间' : '论文库';
  $('delete-session').hidden = view !== 'chat' || !sessionId;
  $('rename-session').hidden = view !== 'chat' || !sessionId;
  $('export-session').hidden = view !== 'chat' || !sessionId;
  document.querySelector('.session-menu').open = false;
  document.querySelector('.scope-picker').open = false;
  if (view === 'chat' && !sessionId) document.querySelector('.scope-picker').open = true;
  if (window.matchMedia('(max-width: 760px)').matches) setSidebar(true, false);
}
async function loadStatus() {
  const value = await api('/api/status');
  $('model-label').textContent = value.model + (value.api_key_ready ? ' · 已配置' : ' · 待配置 Key');
  $('corpus-status').textContent = value.indexed_count ? value.indexed_count + ' 篇可问答' : '导入文献开始';
  $('library-stats').replaceChildren(metric('文献总数', String(value.paper_count)),
    metric('已建立索引', String(value.indexed_count)), metric('已索引片段', String(value.chunk_count)));
  [...$('library-stats').children].forEach((item, i) => item.append(icon(['library', 'check', 'layers'][i])));
  if (value.schema_version < 3) {
    const button = el('button', 'secondary', '备份并启用多文档会话');
    button.onclick = action(async () => {
      if (!confirm('先完整备份，再启用会话文档关联。继续？')) return;
      await api('/api/library/enable-chat', {method:'POST', body:JSON.stringify({confirm_backup:true})});
      notify('已备份并启用会话存储。'); await loadStatus();
    });
    $('library-stats').append(button);
  }
}
async function loadSessions() {
  const sessions = await api('/api/sessions');
  if(sessionId&&!sessions.some(item=>item.id===sessionId)){
    closeStreams();sessionId=null;turns=[];chatSignature='';currentSessionDocuments=[];currentSessionSources=[];scopeSessionId=null;
    localStorage.removeItem('research-rag-session');
    $('conversation').innerHTML=welcome;renderSessionMetrics(null);
    $('scope-summary').textContent='选择文献，新建科研会话。';updateComposer();
  }
  $('session-list').replaceChildren(...sessions.map((s) => {
    const item = el('li');
    const button = el('button', s.id === sessionId ? 'selected' : '');
    button.append(icon('chat'), el('span', 'session-title', s.title));
    button.title = s.title;
    button.onclick = action(() => selectSession(s.id));
    item.append(button);
    return item;
  }));
  if (!sessions.length) $('session-list').append(el('li', 'history-empty', '从第一篇文献，开启新的探索。'));
  return sessions;
}
async function selectSession(id) {
  closeStreams();
  changingSession = true;
  updateComposer();
  sessionId = id;
  localStorage.setItem('research-rag-session', id);
  chatSignature = '';
  turns = [];
  currentSessionDocuments = []; currentSessionSources = [];
  scopeSessionId = null;
  renderSessionMetrics(null);
  $('question').value = '';
  setView('chat');
  try { await Promise.all([loadConversation(), loadSessions()]); }
  finally { changingSession = false; updateComposer(); }
}
async function newSession(ids, allDocuments=false) {
  const chosen = Array.isArray(ids) ? ids : [...selectedIds];
  if (!allDocuments&&!chosen.length) {
    setView('chat'); document.querySelector('.scope-picker').open=true;
    notify('请先在下方选择论文；还没有可问答论文时，可先导入并建立索引。'); return;
  }
  const draft = $('question').value;
  changingSession = true; updateComposer();
  try {
    const session = await api('/api/sessions', {method:'POST', body:JSON.stringify(allDocuments?{all_documents:true}:{document_ids:chosen})});
    await selectSession(session.id); $('question').value=draft;
  } finally { changingSession=false; updateComposer(); if (sessionId) $('question').focus(); }
}
function updateComposer() {
  const busy = changingSession || submitting || turns.some(pending);
  const hasScope = sessionId ? currentSessionDocuments.length>0 : selectedIds.size>0;
  $('send').disabled = busy || !hasScope;
  $('question').disabled = busy;
  $('online-enabled').disabled = true;
  $('stop-generation').hidden = !turns.some(t=>pending(t)&&!t.external);
  $('composer-hint').textContent = changingSession ? '正在打开会话…' : busy ? '正在处理本轮问题，完成后可继续追问。' : !hasScope ? '先选择论文，再发送问题' : 'Enter 发送 · Shift + Enter 换行';
  $('create-scoped-session').disabled = busy || !selectedIds.size;
  $('chat-library').disabled = busy || !papers.some(p=>p.indexed&&!p.deleted_at);
  $('new-session').disabled = changingSession || submitting;
  for (const input of $('scope-documents').querySelectorAll('input')) input.disabled=busy;
  document.querySelector('.chat-view').classList.toggle('start-view', !turns.length);
  updateSourceSummary();
}

async function startNewSession() {
  if (changingSession || submitting) return;
  closeStreams(); sessionId=null; turns=[]; chatSignature='';
  currentSessionDocuments=[]; currentSessionSources=[]; scopeSessionId=null; selectedIds.clear();
  localStorage.removeItem('research-rag-session'); $('question').value=''; $('scope-search').value='';
  $('conversation').innerHTML=welcome; renderSessionMetrics(null); notify(); setView('chat');
  renderScope(); updateComposer(); await loadSessions();
  document.querySelector('.scope-picker').open=true;
  $('chat-view').scrollTop=0;
}
function metric(label, value) {
  const item = el('div', 'metric');
  item.append(el('span', '', label), el('strong', '', value));
  return item;
}
function renderSessionMetrics(metrics) {
  $('session-metrics').hidden = !metrics;
  if (!metrics) return;
  const {usage,context}=metrics;
  const unknownTurns=usage.untracked_turns||0;
  $('session-metrics-summary').textContent = unknownTurns && !usage.call_count
    ? unknownTurns+' 个回合未完成 · 模型用量未知'
    : '已完成回答已记录 '+tokenNumber(usage.total_tokens)+' Token · '+usage.call_count+' 次模型调用'+(unknownTurns?' · 另有 '+unknownTurns+' 个未完成回合用量未知':'');
  const grid=el('div','metrics-grid');
  grid.append(metric('已完成回答的输入 Token',tokenNumber(usage.input_tokens)),metric('已完成回答的输出 Token',tokenNumber(usage.output_tokens)),
    metric('历史文字预算估算',tokenNumber(context.estimated_tokens)));
  $('session-metrics-content').replaceChildren(grid,el('p','metrics-note','历史按 UTF-8 字节和消息封装估算。实际请求按预算选择完整回合，并加入新问题、工具和检索证据；此估算不作为 API 计费 Token。'));
  if (usage.unreported_calls) $('session-metrics-content').append(el('p','metrics-note',usage.unreported_calls+' 次调用未返回完整用量，累计仅包含已返回的数据。'));
  if (unknownTurns) $('session-metrics-content').append(el('p','metrics-note',unknownTurns+' 个未完成回合的模型调用和消耗未完整记录，不包含在上述统计中；未知消耗不按零计算。'));
}
function renderUsage(usage) {
  if (!usage) return el('p', 'metrics-note', '本轮未保存 API 用量明细。');
  const panel = el('details', 'usage');
  const label = usage.reported_calls < usage.call_count ? '已记录' : '本轮';
  const summary = usage.call_count ? `${label}输入 ${tokenNumber(usage.input_tokens)} · 输出 ${tokenNumber(usage.output_tokens)} Token · 模型调用 ${usage.call_count} 次`
    : '本轮未调用模型 · 0 Token';
  panel.append(el('summary', '', summary));
  const grid = el('div', 'metrics-grid');
  grid.append(metric('本轮已记录总用量', `${tokenNumber(usage.total_tokens)} Token`),
    metric('单次最长输入', `${usage.peak_input_estimated ? '约 ' : ''}${tokenNumber(usage.peak_input_tokens)} Token`));
  panel.append(grid, el('p', 'metrics-note', '用量包含各阶段及修复请求。单次最长输入包含该次调用的提示词、对话和依据。'));
  if (usage.peak_input_estimated) panel.append(el('p', 'metrics-note', `${usage.call_count - usage.reported_calls} 次调用未返回用量；这些请求的输入长度按文字估算，不计入 API Token 合计。`));
  if (usage.calls.length) {
    const scroll = el('div', 'usage-table-wrap');
    const table = el('table', 'usage-table');
    const head = el('thead');
    const headings = el('tr');
    for (const title of ['调用', '输入 Token', '输出 Token']) headings.append(el('th', '', title));
    head.append(headings);
    const body = el('tbody');
    usage.calls.forEach((call, index) => {
      const row = el('tr');
      row.append(el('td', '', `${index + 1}. ${stageNames[call.stage] || call.stage}${call.status === 'error' ? '（失败）' : ''}`),
        el('td', '', tokenNumber(call.input_tokens)), el('td', '', tokenNumber(call.output_tokens)));
      row.title = call.model;
      body.append(row);
    });
    table.append(head, body);
    scroll.append(table);
    panel.append(scroll);
  }
  return panel;
}
function renderTrace(trace) {
  const panel=el('details','trace');
  panel.append(el('summary','',trace.duration_ms == null ? '查看工具与上下文记录' : '查看回答过程 · '+(trace.duration_ms/1000).toFixed(1)+' 秒'));
  const stages=el('ol','stages');
  for (const stage of trace.stages) {
    const row=el('li'); const heading=el('div','stage-head');
    heading.append(el('strong','',stage.name),el('span','',statusNames[stage.status]||stage.status));
    row.append(heading,el('p','',stage.summary));
    if (stage.details.length) {
      const details=el('dl');
      for (const field of stage.details) details.append(el('dt','',field.label),el('dd','',field.value));
      row.append(details);
    }
    stages.append(row);
  }
  if (!trace.stages.length) stages.append(el('li','','此回合没有单独记录工具步骤。'));
  panel.append(stages); return panel;
}
function renderTurn(turn) {
  const article = el('article', 'turn');
  article.dataset.jobId = turn.id;
  article.append(el('div', 'question', turn.question), el('div', 'answer-label', 'RESEARCH RAG AGENT'));
  if (turn.online_enabled) article.append(el('small', 'turn-mode', '联网模式 · arXiv'));
  if (pending(turn)) {
    article.setAttribute('aria-busy', 'true');
    const acknowledgement = el('p', 'live-acknowledgement');
    acknowledgement.hidden = true;
    const progress = el('details', 'live-progress');
    progress.open = turn.online_enabled;
    const current = el('summary', 'live-current', turn.status === 'queued' ? '已排队，等待开始处理' : '正在处理问题');
    current.setAttribute('role', 'status');
    progress.append(current, el('ol', 'live-steps'));
    const answer = el('div', 'answer live-answer');
    answer.hidden = true;
    // Announce step changes rather than re-reading the entire answer for every token.
    answer.setAttribute('aria-live', 'off');
    article.append(acknowledgement, progress, answer);
  } else if (['error','cancelled','failed','interrupted'].includes(turn.status)) {
    const card=el('div','error-card');
    card.append(el('p','error',turn.error||'本轮任务未完成，请检查配置后重试。'));
    const code=turn.error_code||turn.result?.error_code;
    const details=turn.error_details||turn.result?.context_budget;
    if(code)card.append(el('small','error-code','错误代码：'+code));
    if(details && Number.isFinite(details.input_estimate) && Number.isFinite(details.input_budget)) {
      card.append(el('p','metrics-note','输入预算估算 '+details.input_estimate.toLocaleString()+' / '+details.input_budget.toLocaleString()+'（保守估算，非计费 Token）。'));
    }
    const actions=el('div','answer-actions');
    const retry=el('button','secondary','重新填写问题');
    retry.onclick=()=>{$('question').value=turn.question;$('question').focus();notify();};
    actions.append(retry);
    if(['context_budget_exceeded','missing_key','model_connection','model_timeout','provider_error','target_unavailable'].includes(code)) {
      const settings=el('button','secondary','模型与检索设置');settings.onclick=()=>$('open-settings').click();actions.append(settings);
    }
    card.append(actions);article.append(card);
  } else {
    const result = turn.result;
    const answer = el('div', 'answer');
    answer.innerHTML = result.answer_html;
    answer.onclick = action(async (event) => {
      const citation = event.target.closest('[data-reference]');
      if (citation) {
        event.preventDefault();
        const ref = result.references.find((r) => String(r.number) === citation.dataset.reference);
        if (ref) await openReference(ref, citation.closest('p,li')?.textContent || '');
      }
    });
    article.append(answer);
    if (result.answer_status === 'verified_partial') {
      article.append(el('p', 'warning-note', '部分回答 · 仅展示通过逐项证据核验的结论，未完成要求已列出。'));
    }
    const reranks = result.reranking || [];
    if (reranks.some(r => r.status === 'fallback')) {
      article.append(el('p', 'warning-note', '本轮重排序未完成，已使用原检索顺序；可在回答过程查看记录。'));
    }
    if (result.references.length) {
      const references = el('div', 'references');
      references.append(el('h3', '', '参考文献'));
      for (const ref of result.references) {
        const button = el('button', 'reference', `[${ref.number}] ${ref.title}`);
        button.append(el('small', '', [ref.venue, ref.published, ref.has_original ? '查看原文 ↗' : '查看来源 ↗'].filter(Boolean).join(' · ')));
        button.onclick = action(() => openReference(ref));
        references.append(button);
      }
      article.append(references);
    }
    for(const warning of result.warnings||[]) article.append(el('p','warning-note',warning));
    const tools=el('div','answer-actions');
    const copy=el('button','secondary','复制回答');
    copy.onclick=action(async()=>{await navigator.clipboard.writeText(result.answer_text);notify('回答已复制。');});
    const regenerate=el('button','secondary','重新生成');
    regenerate.onclick=()=>{if(turns.some(pending))return;$('question').value=turn.question;$('composer').requestSubmit();};
    tools.append(copy,regenerate);article.append(tools,renderUsage(result.usage),renderTrace(result.trace));
  }
  if (turn.resume_run && !pending(turn) && turn.status !== 'completed') {
    const run = turn.resume_run;
    const resume = el('button','secondary',run.unknown_calls ? '从断点继续并重试未确认步骤' : '从断点继续');
    resume.disabled = turns.some(pending);
    resume.onclick = action(async()=>{
      if(turns.some(pending))return;
      await api(`/api/sessions/${sessionId}/messages`,{method:'POST',body:JSON.stringify({
        question:run.question,resume_run_id:run.run_id,retry_unknown:run.unknown_calls>0})});
      await loadConversation();
    });
    article.append(resume);
  }
  return article;
}

function closeStreams() {
  for (const source of liveStreams.values()) source.close();
  liveStreams.clear();
  liveSnapshots.clear();
}
function showLiveSnapshot(id, value) {
  const article = $('conversation').querySelector(`[data-job-id="${id}"]`);
  const answer = article?.querySelector('.live-answer');
  if (!answer) return;
  const conversation = $('conversation');
  const atBottom = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 100;
  const acknowledgement = article.querySelector('.live-acknowledgement');
  acknowledgement.textContent = value.acknowledgement;
  acknowledgement.hidden = !value.acknowledgement;
  const current = value.progress.at(-1);
  if (current) article.querySelector('.live-current').textContent = current.message;
  const steps = article.querySelector('.live-steps');
  if (steps.children.length !== value.progress.length) {
    steps.replaceChildren(...value.progress.map((step) => {
      const item = el('li');
      item.append(el('span', '', step.message), el('small', '', `${(step.elapsed_ms / 1000).toFixed(1)}s`));
      return item;
    }));
  }
  if (answer.innerHTML !== value.answer_html) answer.innerHTML = value.answer_html;
  answer.hidden = !value.answer_html;
  if (atBottom) conversation.scrollTop = conversation.scrollHeight;
}
function syncStreams() {
  const jobs = turns.filter(t=>pending(t)&&!t.external);
  const ids = new Set(jobs.map(t => t.id));
  $('conversation').classList.toggle('is-streaming', jobs.length > 0);
  for (const [id, source] of liveStreams) {
    if (!ids.has(id)) { source.close(); liveStreams.delete(id); liveSnapshots.delete(id); }
  }
  for (const job of jobs) {
    if (liveSnapshots.has(job.id)) showLiveSnapshot(job.id, liveSnapshots.get(job.id));
    if (liveStreams.has(job.id)) continue;
    const selected = sessionId;
    const source = new EventSource(`/api/jobs/${job.id}/events`);
    liveStreams.set(job.id, source);
    const active = () => selected === sessionId && liveStreams.get(job.id) === source;
    source.addEventListener('snapshot', (event) => {
      if (!active()) return;
      const value = JSON.parse(event.data);
      liveSnapshots.set(job.id, value);
      showLiveSnapshot(job.id, value);
    });
    source.addEventListener('complete', action(async () => {
      if (!active()) return;
      source.close();
      liveStreams.delete(job.id);
      liveSnapshots.delete(job.id);
      await loadConversation();
      await Promise.all([loadSessions(), loadPapers(), loadStatus()]);
    }));
    source.onopen = () => {
      if (active() && liveSnapshots.has(job.id)) showLiveSnapshot(job.id, liveSnapshots.get(job.id));
    };
    source.onerror = () => {
      if (!active()) return;
      const current = $('conversation').querySelector(`[data-job-id="${job.id}"] .live-current`);
      if (current) current.textContent = '进度连接中断，正在重新连接…';
    };
  }
}
async function loadConversation() {
  if (!sessionId) return;
  const selected = sessionId;
  const request = ++conversationRequest;
  const data = await api(`/api/sessions/${selected}`);
  if (selected !== sessionId || request !== conversationRequest) return;
  turns = data.turns;
  currentSessionDocuments = data.documents.map(d=>d.document_id);
  currentSessionSources = data.documents;
  if (scopeSessionId !== selected) {
    selectedIds = new Set(currentSessionDocuments); scopeSessionId=selected; renderScope();
  }
  $('rename-session').hidden=false; $('export-session').hidden=false;
  $('export-session').href='/api/sessions/'+selected+'/export';
  renderSessionMetrics(data.turns.length ? data.metrics : null);
  const signature = JSON.stringify(turns.map(t => [t.id, t.status]));
  if (signature !== chatSignature) {
    const atBottom = $('conversation').scrollHeight - $('conversation').scrollTop - $('conversation').clientHeight < 100;
    chatSignature = signature;
    if (!turns.length) $('conversation').innerHTML = welcome;
    else $('conversation').replaceChildren(...turns.map(renderTurn));
    if (atBottom) $('conversation').scrollTop = $('conversation').scrollHeight;
  }
  syncStreams();
  updateComposer();
}
async function sendQuestion(event) {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!question || changingSession || submitting || turns.some(pending)) return;
  if (!sessionId && !selectedIds.size) {
    document.querySelector('.scope-picker').open=true;
    notify('请先选择要提问的论文。'); return;
  }
  notify();
  submitting = true;
  updateComposer();
  try {
    if (!sessionId) await newSession();
    await api(`/api/sessions/${sessionId}/messages`, {method: 'POST', body: JSON.stringify({question, online_enabled: $('online-enabled').checked})});
    $('question').value = '';
    await loadConversation();
    $('conversation').scrollTop = $('conversation').scrollHeight;
  } finally {
    submitting = false;
    updateComposer();
  }
}
async function loadPapers() {
  papers = await api('/api/papers'+($('show-trash').checked?'?deleted=1':''));
  const active=papers.filter(p=>!p.deleted_at);
  $('paper-count').textContent=active.length;
  const ready=new Set(active.filter(p=>p.indexed).map(p=>p.id));
  selectedIds=new Set([...selectedIds].filter(id=>ready.has(id)));
  if (!selectionInitialized && !sessionId) { document.querySelector('.scope-picker').open=true; selectionInitialized=true; }
  bulkIds=new Set([...bulkIds].filter(id=>papers.some(p=>p.id===id)));
  const current=$('tag-filter').value;
  $('tag-filter').replaceChildren(el('option','','全部标签'));
  $('tag-filter').firstChild.value='';
  for (const tag of [...new Set(papers.flatMap(p=>p.tags||[]))].sort()) {
    const option=el('option','',tag); option.value=tag; $('tag-filter').append(option);
  }
  $('tag-filter').value=[...$('tag-filter').options].some(o=>o.value===current)?current:'';
  renderPapers(); renderScope();
}
function renderPapers() {
  const filtered=filteredPapers();
  $('library-heading').textContent=($('show-trash').checked?'回收站':'全部文献')+' · '+filtered.length;
  $('paper-list').replaceChildren(...filtered.map(paper=>{
    const card=el('li','paper-card');
    const meta=el('div','paper-meta'); const label=el('label','check-label');
    const check=el('input'); check.type='checkbox'; check.checked=bulkIds.has(paper.id);
    check.setAttribute('aria-label','选择 '+paper.title);
    check.onchange=()=>{if(check.checked)bulkIds.add(paper.id);else bulkIds.delete(paper.id);updateSelection();};
    label.append(check,icon('file'),document.createTextNode(paper.format.toUpperCase()));
    const state=paper.deleted_at?'已移入回收站':paper.processing_job_id?'处理中':paper.indexed?'可问答':paper.status==='failed'?'解析失败':'待建索引';
    meta.append(label,el('span',paper.indexed?'ready-label':'',state));
    card.append(meta,el('h3','',paper.title),el('div','paper-filename',paper.filename),
      el('p','',formatSize(paper.file_size)+' · '+paper.chunk_count+' 个片段 · '+paper.created_at.slice(0,10)));
    const tags=el('div','paper-tags'); for(const tag of paper.tags||[]) tags.append(el('span','tag',tag));card.append(tags);
    const actions=el('div','paper-actions');
    if(!paper.deleted_at) {
      const open=el('button','secondary','阅读原文 ↗');open.onclick=action(()=>openPaper(paper));actions.append(open);
      const edit=el('button','secondary','编辑信息');edit.onclick=()=>openMetadata(paper);actions.append(edit);
      const parse=el('button','secondary','重新解析');parse.onclick=action(async()=>{
        await api('/api/papers/'+paper.id+'/reparse',{method:'POST',body:JSON.stringify({parse_options:parseOptions()})});
        await loadLibraryJobs();
      });actions.append(parse);
      if(paper.indexed){const chunks=el('button','secondary','查看分块');chunks.onclick=action(()=>openChunks(paper));actions.append(chunks);}
    } else {
      const restore=el('button','secondary','恢复文献');restore.onclick=action(async()=>{
        await api('/api/library/batch',{method:'POST',body:JSON.stringify({action:'restore',document_ids:[paper.id]})});
        await loadPapers();await loadStatus();
      });actions.append(restore);
    }
    card.append(actions);return card;
  }));
  if (!filtered.length) {
    const empty = el('li', 'empty');
    const inTrash = $('show-trash').checked;
    const hasFilter = $('paper-search').value.trim() || $('type-filter').value || $('status-filter').value || $('tag-filter').value;
    empty.append(icon(inTrash ? 'check' : 'library'),
      el('strong', '', inTrash ? '回收站为空' : hasFilter ? '没有找到匹配的文献' : '研究，从第一篇文献开始'),
      el('p', '', inTrash ? '移入回收站的文献会显示在这里。' : hasFilter ? '试试其他关键词，或调整筛选条件。' : '导入 PDF、Word、Markdown 或 TXT，建立索引后即可提问。'));
    $('paper-list').append(empty);
  }
  updateSelection();
}
async function openReference(ref, paragraph='') {
  const location=ref.reader_url ? await api(ref.reader_url) : ref;
  const paper=papers.find(p=>p.id===ref.paper_id)||{id:ref.paper_id,title:ref.title,has_original:true};
  await openPaper({...paper,format:location.format||paper.format,reader_index_id:location.index_id},
    location.pages||[],location.locations||[],paragraph);
}
function externalLink(href, text) {
  const link = el('a', '', text);
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}
async function openPaper(paper, pages = [], locations = [], paragraph = '') {
  const request = ++readerRequest;
  readerPaper = paper;
  selectedPassage = '';
  $('ask-selection').disabled = true;
  $('reader-title').textContent = paper.title;
  $('reader-content').replaceChildren(el('p','reader-loading','正在读取原文…'));
  $('reader-footer').replaceChildren();
  $('reader').hidden = false;
  document.body.classList.add('reading');
  $('reader-hint').textContent = locations.length ? '已匹配原文依据，可定位查看。' : '全文阅读；选中文字可提问。';
  if (paper.source) $('reader-footer').append(externalLink(paper.source, '论文来源 ↗'));
  if (!paper.has_original) {
    $('reader-content').append(el('p', '', '当前没有保存原始文件，请通过来源链接访问。'));
    return;
  }
  const url = `/api/papers/${encodeURIComponent(paper.id)}`;
  $('reader-footer').append(externalLink(url + '/original', '原始文件 ↗'));
  const start=pages[0]||locations[0]?.page||1;
  const params=new URLSearchParams({page:String(start),limit:'4'});
  if(paper.reader_index_id)params.set('index_id',paper.reader_index_id);
  const documentData = await api(url + '/reader?'+params);
  if(documentData.page>1) {
    const previous=el('button','secondary','上一组原文');previous.onclick=action(()=>openPaper(paper,[Math.max(1,start-4)]));
    $('reader-footer').append(previous);
  }
  if(start+documentData.pages.length-1<documentData.total_pages) {
    const more=el('button','secondary','下一组原文');more.onclick=action(()=>openPaper(paper,[start+documentData.pages.length]));
    $('reader-footer').append(more);
  }
  if (request !== readerRequest) return;
  $('reader-content').replaceChildren();
  // Prefer the exact quotation next to the clicked citation over other passages.
  const quotes = [...paragraph.matchAll(/[“「\"]([^”」\"]{20,})[”」\"]/g)].map(m => m[1]);
  const normalized = (text) => {
    let value = ''; const offsets = [];
    for (let i = 0; i < text.length; i++) {
      for (const char of text[i].normalize('NFKC').toLowerCase()) {
        if (/[\p{L}\p{N}]/u.test(char)) { value += char; offsets.push(i); }
      }
    }
    return {value, offsets};
  };
  const quotedLocations = [];
  for (const page of documentData.pages) {
    const source = normalized(page.text);
    for (const quote of quotes) {
      const value = normalized(quote).value;
      const start = source.value.indexOf(value);
      if (value && start >= 0) quotedLocations.push({page: page.page, start: source.offsets[start], end: source.offsets[start + value.length - 1] + 1});
    }
  }
  if (quotedLocations.length) locations = quotedLocations;
  $('reader-hint').textContent = locations.length ? '已高亮引用依据，点击页码定位。' : '全文阅读；选中文字可提问。';
  for (const page of documentData.pages) {
    const section = el('section', 'source-page');
    section.id = `source-page-${page.page}`;
    section.append(el('h3', '', paper.format === 'pdf' ? `第 ${page.page} 页` : `原文分段 ${page.page}`));
    const ranges = locations.filter(l => l.page === page.page).sort((a,b) => a.start - b.start);
    if (paper.format === 'pdf') {
      const sheet = el('div', 'pdf-sheet');
      sheet.style.aspectRatio = `${page.width} / ${page.height}`;
      const image = el('img');
      image.src = `${url}/pages/${page.page}.png`;
      image.alt = ''; image.loading = 'lazy'; image.draggable = false;
      const layer = el('div', 'pdf-text-layer');
      layer.setAttribute('aria-label', `第 ${page.page} 页文字`);
      for (const char of page.characters) {
        if (!char.box) { layer.append(document.createTextNode(char.text)); continue; }
        const [x0,y0,x1,y1] = char.box;
        const highlighted = ranges.some(r => char.offset >= r.start && char.offset < r.end);
        const span = el(highlighted ? 'mark' : 'span', 'pdf-char', char.text);
        Object.assign(span.style, {left: `${x0 / page.width * 100}%`, top: `${y0 / page.height * 100}%`,
          width: `${(x1-x0) / page.width * 100}%`, height: `${(y1-y0) / page.height * 100}%`,
          fontSize: `${(y1-y0) / page.width * 100}cqw`});
        layer.append(span);
      }
      sheet.append(image, layer);
      section.append(sheet);
    } else {
      const text = el('pre', 'source-text');
      let offset = 0;
      for (const range of ranges) {
        if (range.start < offset) continue;
        text.append(document.createTextNode(page.text.slice(offset, range.start)));
        text.append(el('mark', '', page.text.slice(range.start, range.end)));
        offset = range.end;
      }
      text.append(document.createTextNode(page.text.slice(offset)));
      section.append(text);
    }
    $('reader-content').append(section);
  }
  const targets = [...new Set(locations.map(l => l.page).concat(pages))];
  for (const page of targets) {
    const button = el('button', 'secondary', paper.format==='pdf'?`第 ${page} 页`:`原文分段 ${page}`);
    button.onclick = () => $(`source-page-${page}`)?.scrollIntoView({block: 'start'});
    $('reader-footer').append(button);
  }
  const target = $('reader-content').querySelector('mark') || $(`source-page-${targets[0]}`);
  if (target) target.scrollIntoView({block: 'center'});
}
async function loadLibraryJobs() {
  const jobs = await api('/api/library/jobs');
  watchLibraryJobs(jobs);
  $('rebuild').disabled = jobs.some(pending);
  const signature = JSON.stringify(jobs);
  if (signature !== librarySignature) {
    librarySignature = signature;
    $('import-jobs').replaceChildren(...jobs.slice(0, 4).map(job => {
      const label = job.kind === 'index' ? '更新索引' : job.kind==='reparse'?'重新解析':'导入文档';
      const text = job.status === 'queued' ? '已排队' : job.status === 'running' ? '正在处理…' : job.error || job.result?.message;
      const note=el('div', 'job-note' + (job.status === 'error' ? ' error' : ''), `${label} · ${text}`);note.dataset.libraryJob=job.id;
      if(job.result?.records?.length){
        const details=el('details');details.append(el('summary','','逐篇处理结果'));
        for(const row of job.result.records)details.append(el('div','',row.filename+' · '+(row.status==='completed'?(row.reused?'已复用索引':'已建立索引')+' · '+row.chunk_count+' 个片段':row.message||row.code)));
        note.append(details);
      }
      if(job.status==='error'&&job.document_id&&['import','reparse'].includes(job.kind)){
        const retry=el('button','secondary','按当前解析设置重试');
        retry.onclick=action(async()=>{
          await api('/api/papers/'+job.document_id+'/reparse',{method:'POST',body:JSON.stringify({parse_options:parseOptions()})});
          await loadLibraryJobs();
        });note.append(retry);
      }
      return note;
    }));
    await Promise.all([loadPapers(), loadStatus()]);
  }
}
async function importFiles(files) {
  notify();
  for (const file of files) {
    if (file.size > 20 * 1024 * 1024) throw new Error(`${file.name} 超过 20 MB。`);
    const body = new FormData();
    body.append('file', file);
    body.append('parse_options',JSON.stringify(parseOptions()));
    await api('/api/papers', {method: 'POST', body});
  }
  $('upload').value = '';
  await loadLibraryJobs();
}
$('new-session').onclick = action(startNewSession);
$('delete-session').onclick = action(async () => {
  if (!sessionId || !confirm('删除这个会话及其回答记录？论文文件会保留。')) return;
  await api(`/api/sessions/${sessionId}`, {method: 'DELETE'});
  closeStreams();
  sessionId = null;
  localStorage.removeItem('research-rag-session');
  $('scope-summary').textContent='选择文献，新建科研会话。';
  $('rename-session').hidden=true;$('export-session').hidden=true;
  turns = [];
  const sessions = await loadSessions();
  if (sessions.length) await selectSession(sessions[0].id);
  else { $('conversation').innerHTML = welcome; renderSessionMetrics(null); setView('chat'); updateComposer(); }
});
$('show-chat').onclick = () => setView('chat');
$('show-library').onclick = action(async () => { setView('library'); await Promise.all([loadPapers(), loadLibraryJobs()]); });
$('composer').onsubmit = action(sendQuestion);
$('question').onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
};
$('chat-view').addEventListener('click', (event) => {
  const button = event.target.closest('[data-question]');
  if (button) { $('question').value = button.dataset.question; $('question').focus(); }
});
$('close-reader').onclick = () => {
  readerRequest++;
  $('reader').hidden = true;
  document.body.classList.remove('reading');
  $('reader-content').replaceChildren();
};
$('expand-reader').onclick = () => {
  const expanded = $('reader').classList.toggle('expanded');
  $('expand-reader').textContent = expanded ? '返回侧栏' : '放大阅读';
};
document.addEventListener('selectionchange', () => {
  const selection = window.getSelection();
  if (!selection.rangeCount || !$('reader-content').contains(selection.anchorNode) || !$('reader-content').contains(selection.focusNode)) return;
  selectedPassage = selection.toString().trim();
  $('ask-selection').disabled = !selectedPassage;
});
$('ask-selection').onclick = action(async () => {
  if (!selectedPassage || !readerPaper) return;
  if (selectedPassage.length > 6000) { notify('选中的内容过长，请缩小到需要讨论的段落。'); return; }
  const passage=selectedPassage, paper=readerPaper;
  if (!currentSessionDocuments.includes(paper.id)) await newSession([paper.id]);
  setView('chat');
  $('reader').classList.remove('expanded');
  $('expand-reader').textContent = '放大阅读';
  $('question').value = `关于论文《${readerPaper.title}》的以下原文：\n“${passage}”\n\n请解释这段话。`;
  $('question').focus();
});
$('paper-search').oninput = renderPapers;
$('upload').onchange = action(event => importFiles([...event.target.files]));
$('dropzone').ondragover = (event) => { event.preventDefault(); $('dropzone').classList.add('drag'); };
$('dropzone').ondragleave = () => $('dropzone').classList.remove('drag');
$('dropzone').ondrop = action(async (event) => { event.preventDefault(); $('dropzone').classList.remove('drag'); await importFiles([...event.dataTransfer.files]); });
$('rebuild').onclick = action(async () => {
  $('rebuild').disabled = true;
  try { await api('/api/library/index', {method:'POST',body:JSON.stringify({chunk_config:chunkConfig()})}); await loadLibraryJobs(); }
  finally { await loadLibraryJobs(); }
});
async function poll() {
  try {
    const wasPending = turns.some(pending);
    if (sessionId) await loadConversation();
    if (wasPending && !turns.some(pending)) await Promise.all([loadSessions(), loadPapers(), loadStatus()]);
    if (activeView === 'library') await loadLibraryJobs();
  } catch (error) { notify(`连接中断：${error.message}。服务恢复后会自动重新连接。`); }
  setTimeout(poll, 1800);
}
function setOnlineMode() {
  $('online-enabled').checked=false;
  $('mode-label').textContent='所选本地文献';
}
setOnlineMode(localStorage.getItem('research-rag-online') === 'true');
$('online-enabled').onchange = () => setOnlineMode($('online-enabled').checked);
updateComposer();
action(async () => {
  try {
    await Promise.all([loadStatus(), loadPapers(), loadSettings()]);
    const sessions = await loadSessions();
    if (!sessions.some(s => s.id === sessionId)) sessionId = sessions[0]?.id || null;
    if (sessionId) await selectSession(sessionId);
    if (new URLSearchParams(location.search).get('view')==='library') setView('library');
    poll();
  } finally { changingSession = false; updateComposer(); }
})();

const sidebarBackdrop = el('button', 'sidebar-backdrop');
sidebarBackdrop.setAttribute('aria-label', '关闭会话栏');
sidebarBackdrop.tabIndex = -1;
document.body.append(sidebarBackdrop);
sidebarBackdrop.onclick = () => { setSidebar(true, false); $('toggle-sidebar').focus(); };
function setSidebar(collapsed, persist = true) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  $('toggle-sidebar').setAttribute('aria-expanded', String(!collapsed));
  $('toggle-sidebar').title = collapsed ? '展开会话栏' : '收起会话栏';
  if (persist) localStorage.setItem('research-rag-sidebar-collapsed', String(collapsed));
}
const narrowScreen = window.matchMedia('(max-width: 760px)');
setSidebar(narrowScreen.matches || localStorage.getItem('research-rag-sidebar-collapsed') === 'true', false);
narrowScreen.addEventListener('change', () => setSidebar(narrowScreen.matches || localStorage.getItem('research-rag-sidebar-collapsed') === 'true', false));
$('toggle-sidebar').onclick = () => setSidebar(!document.body.classList.contains('sidebar-collapsed'));
document.addEventListener('click', event => {
  for (const selector of ['.scope-picker', '.session-menu']) {
    const details = document.querySelector(selector);
    if (!details.contains(event.target) && (selector !== '.scope-picker' || sessionId)) details.open = false;
  }
});
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  for (const selector of ['.scope-picker', '.session-menu']) {
    const details=document.querySelector(selector);
    const restore=details.open && details.contains(document.activeElement);
    details.open=false;
    if (restore) details.querySelector('summary').focus();
  }
  if (narrowScreen.matches && !document.body.classList.contains('sidebar-collapsed')) {
    setSidebar(true, false); $('toggle-sidebar').focus();
  }
});

function formatSize(bytes) { return bytes<1024*1024?(bytes/1024).toFixed(1)+' KB':(bytes/1024/1024).toFixed(1)+' MB'; }
function filteredPapers() {
  const query=$('paper-search').value.trim().toLocaleLowerCase();
  const type=$('type-filter').value,state=$('status-filter').value,tag=$('tag-filter').value;
  const values=papers.filter(p=>Boolean(p.deleted_at)===$('show-trash').checked)
    .filter(p=>(!type||p.format===type)&&(!tag||(p.tags||[]).includes(tag)))
    .filter(p=>!state||(state==='ready'?p.indexed:state==='failed'?p.status==='failed':!p.indexed))
    .filter(p=>(p.title+' '+p.filename+' '+(p.tags||[]).join(' ')).toLocaleLowerCase().includes(query));
  if($('sort-order').value==='title')values.sort((a,b)=>a.title.localeCompare(b.title,'zh-CN'));
  if($('sort-order').value==='size')values.sort((a,b)=>b.file_size-a.file_size);
  return values;
}
function updateSelection() {
  $('selection-count').textContent='已选 '+bulkIds.size+' 篇';
  $('chat-selected').disabled=!bulkIds.size||$('show-trash').checked;
  $('index-selected').disabled=!bulkIds.size||$('show-trash').checked;
  $('remove-selected').hidden=$('show-trash').checked;
  $('restore-selected').hidden=!$('show-trash').checked;
  $('remove-selected').disabled=!bulkIds.size;$('restore-selected').disabled=!bulkIds.size;
  const visible=filteredPapers();$('select-visible').checked=visible.length>0&&visible.every(p=>bulkIds.has(p.id));
}
function renderScope() {
  const ready=papers.filter(p=>p.indexed&&!p.deleted_at);
  const query=$('scope-search').value.trim().toLocaleLowerCase();
  const visible=ready.filter(p=>(p.title+' '+p.filename+' '+(p.tags||[]).join(' ')).toLocaleLowerCase().includes(query));
  $('chat-all-library').disabled=!ready.length;
  $('scope-documents').replaceChildren(...visible.map(p=>{
    const label=el('label','check-label source-option');const input=el('input');input.type='checkbox';input.checked=selectedIds.has(p.id);
    label.classList.toggle('selected', input.checked);
    input.onchange=()=>{
      if(input.checked)selectedIds.add(p.id);else selectedIds.delete(p.id);
      label.classList.toggle('selected', input.checked);updateComposer();
    };
    const text=el('span','source-option-text');text.append(el('strong','',p.title),el('small','',p.filename));
    label.append(input,icon('file'),text);return label;
  }));
  if(!visible.length) $('scope-documents').append(el('p','source-empty',ready.length?'没有找到匹配论文，请换个关键词。':
    papers.some(p=>!p.deleted_at)?'论文已导入，建立索引后就会显示在这里。':'还没有论文。点击「导入论文」，添加你的第一篇文献。'));
  $('scope-search').hidden=!ready.length;
  updateComposer();
}
function updateSourceSummary() {
  const bound=Boolean(sessionId);
  const ids=bound?currentSessionDocuments:[...selectedIds];
  const names=ids.map(id=>papers.find(p=>p.id===id)?.title || currentSessionSources.find(d=>d.document_id===id)?.filename || '论文');
  $('source-heading').textContent=bound?'当前会话的论文':'选择要提问的论文';
  $('scope-toggle-label').textContent=bound?'切换论文':'选择论文';
  const picking=document.querySelector('.scope-picker').open;
  $('scope-count').textContent=bound&&!picking?currentSessionDocuments.length+' 篇':selectedIds.size?'已选 '+selectedIds.size+' 篇':'尚未选择';
  const summary=names.length?names.slice(0,2).join(' · ')+(names.length>2?' 等 '+names.length+' 篇':''):
    papers.some(p=>p.indexed&&!p.deleted_at)?'选择一篇精读，或勾选多篇进行比较。':
    papers.some(p=>!p.deleted_at)?'先到论文库建立索引，再回来开始问答。':'从导入第一篇论文开始，支持 PDF、Word、Markdown 和 TXT。';
  if ($('scope-summary').textContent!==summary) $('scope-summary').textContent=summary;
  $('scope-summary').title=names.join(' · ');
  $('scope-picker-note').textContent=bound?'选择其他论文后将新建会话，当前会话的文献保持不变。':'可选择一篇精读，也可以多篇比较。';
  $('create-scoped-session').firstChild.textContent=bound?'用所选论文新建会话 ':'选好了，开始提问 ';
  $('mode-label').textContent=ids.length?'本地论文 · '+ids.length+' 篇':'尚未选择论文';
  $('question').placeholder=bound?'向当前论文提问，或接着上一轮追问…':selectedIds.size?'想了解这些论文的哪些内容？':'先在上方选择论文，也可以先写好你的问题…';
  const hasDocuments=papers.some(p=>!p.deleted_at), hasReady=papers.some(p=>p.indexed&&!p.deleted_at);
  $('welcome-library').lastChild.textContent=hasDocuments?hasReady?'管理 / 导入':'去建立索引':'导入论文';
  document.querySelector('.source-panel').classList.toggle('no-documents', !hasDocuments);
  document.querySelector('.source-panel').classList.toggle('needs-index', hasDocuments&&!hasReady);
}
function parseOptions() { return {backend:$('parse-backend').value,ocr:$('parse-ocr').checked,ocr_language:$('parse-language').value,max_pages:Number($('parse-max-pages').value),max_blocks:Number($('parse-max-blocks').value)}; }
function chunkConfig() { return {strategy:$('chunk-strategy').value,max_tokens:Number($('chunk-tokens').value),max_chars:Number($('chunk-chars').value),max_chunks:Number($('chunk-limit').value),overlap_chars:0}; }
function openMetadata(paper) {
  metadataPaper=paper;$('metadata-title').value=paper.title;$('metadata-tags').value=(paper.tags||[]).join(', ');
  $('metadata-dialog').showModal();
}
async function openChunks(paper,start=0) {
  const data=await api('/api/papers/'+paper.id+'/chunks?start='+start);
  $('reader-title').textContent=paper.title+' · 已保存分块';$('reader-content').replaceChildren();$('reader-footer').replaceChildren();
  $('reader-hint').textContent='索引版本 '+data.index_id.slice(0,10)+' · '+data.total+' 个片段';
  $('ask-selection').disabled=true;readerPaper=null;selectedPassage='';
  $('reader').hidden=false;document.body.classList.add('reading');
  for(const chunk of data.chunks){
    const section=el('section','source-page');section.append(el('h3','',(chunk.section_name||'正文')+(chunk.page_number?' · 第 '+chunk.page_number+' 页':'')),
      el('pre','source-text',chunk.text),el('small','',chunk.chunk_id));$('reader-content').append(section);
  }
  if(start>0){const previous=el('button','secondary','上一组');previous.onclick=action(()=>openChunks(paper,Math.max(0,start-10)));$('reader-footer').append(previous);}
  if(start+data.chunks.length<data.total){const next=el('button','secondary','下一组');next.onclick=action(()=>openChunks(paper,start+10));$('reader-footer').append(next);}
}
function watchLibraryJobs(jobs) {
  const active=new Set(jobs.filter(pending).map(j=>j.id));
  for(const [id,stream]of libraryStreams){if(!active.has(id)){stream.close();libraryStreams.delete(id);}}
  for(const id of active){
    if(libraryStreams.has(id))continue;
    const stream=new EventSource('/api/jobs/'+id+'/events');libraryStreams.set(id,stream);
    stream.addEventListener('snapshot',event=>{
      const value=JSON.parse(event.data);const message=value.progress.at(-1)?.message;
      const note=document.querySelector('[data-library-job="'+id+'"]');if(note&&message)note.textContent=message;
    });
    stream.addEventListener('complete',action(async()=>{stream.close();libraryStreams.delete(id);await loadLibraryJobs();}));
  }
}
async function loadSettings() {
  currentSettings=await api('/api/settings');const config=currentSettings.config;
  $('model-provider').replaceChildren(...Object.keys(currentSettings.providers).map(name=>{const option=el('option','',name);option.value=name;return option;}));
  const name=Object.keys(currentSettings.providers).find(n=>currentSettings.providers[n].provider===config.provider);
  $('model-provider').value=name||'DeepSeek';$('model-name').value=config.model;$('model-url').value=config.base_url;
  $('model-temperature').value=config.temperature;$('model-output').value=config.max_output_tokens;$('model-context').value=config.context_window;
  $('model-stream').checked=config.stream;$('model-tools').checked=config.supports_tools;
  $('model-retry').checked=currentSettings.retry;$('model-grounded').checked=currentSettings.grounded;
  $('evidence-order').value=currentSettings.evidence_order;$('model-key').value='';
  $('agent-mode').value=currentSettings.agent_mode||'auto';
  $('model-memory').checked=currentSettings.memory!==false;
  $('model-claim-audit').checked=currentSettings.claim_audit!==false;
  $('model-rerank').checked=currentSettings.rerank===true;
  $('key-status').textContent=currentSettings.api_key_ready?'当前服务已有 Key。留空可保留，或输入新 Key 替换。':'尚未配置 Key。文献导入和原文阅读无需 Key。';
  const custom=['openai_compatible','bailian'].includes(config.provider);$('model-url').readOnly=!custom;
}
function settingsPayload() {
  return {provider_name:$('model-provider').value,model:$('model-name').value.trim(),base_url:$('model-url').value.trim(),
    api_key:$('model-key').value,temperature:Number($('model-temperature').value),max_output_tokens:Number($('model-output').value),
    context_window:Number($('model-context').value),stream:$('model-stream').checked,supports_tools:$('model-tools').checked,
    retry:$('model-retry').checked,grounded:$('model-grounded').checked,evidence_order:$('evidence-order').value,
    agent_mode:$('agent-mode').value,memory:$('model-memory').checked,
    claim_audit:$('model-claim-audit').checked,rerank:$('model-rerank').checked};
}
$('model-provider').onchange=()=>{
  const preset=currentSettings.providers[$('model-provider').value];$('model-name').value=preset.model;
  $('model-url').value=preset.base_url;$('model-url').readOnly=!['openai_compatible','bailian'].includes(preset.provider);
  $('model-key').value='';$('model-tools').checked=preset.provider!=='openai_compatible';
  $('key-status').textContent='请确认当前供应商的模型、地址和 Key。';
};
$('open-settings').onclick=action(async()=>{await loadSettings();$('settings-dialog').showModal();});
$('close-settings').onclick=()=>$('settings-dialog').close();
$('settings-form').onsubmit=action(async event=>{
  event.preventDefault();await api('/api/settings',{method:'POST',body:JSON.stringify(settingsPayload())});
  $('model-key').value='';$('settings-dialog').close();await loadStatus();notify('设置已保存于当前服务内存。');
});
$('clear-model-key').onclick=action(async()=>{
  await api('/api/settings',{method:'POST',body:JSON.stringify({...settingsPayload(),api_key:'',clear_key:true})});
  await loadSettings();await loadStatus();
});
$('create-scoped-session').onclick=action(newSession);
$('chat-library').onclick=action(()=>newSession([],true));
$('chat-all-library').onclick=action(()=>newSession([],true));
$('chat-selected').onclick=action(()=>newSession([...bulkIds]));
$('index-selected').onclick=action(async()=>{
  await api('/api/library/index',{method:'POST',body:JSON.stringify({document_ids:[...bulkIds],chunk_config:chunkConfig()})});
  await loadLibraryJobs();
});
$('remove-selected').onclick=action(async()=>{
  if(!confirm('将所选 '+bulkIds.size+' 篇文献移入回收站？原文件和历史索引会保留，相关会话将暂停使用。'))return;
  await api('/api/library/batch',{method:'POST',body:JSON.stringify({action:'delete',document_ids:[...bulkIds]})});
  bulkIds.clear();await loadPapers();await loadStatus();await loadSessions();
});
$('restore-selected').onclick=action(async()=>{
  await api('/api/library/batch',{method:'POST',body:JSON.stringify({action:'restore',document_ids:[...bulkIds]})});
  bulkIds.clear();await loadPapers();await loadStatus();
});
$('show-trash').onchange=action(async()=>{bulkIds.clear();await loadPapers();});
$('select-visible').onchange=()=>{for(const paper of filteredPapers()){if($('select-visible').checked)bulkIds.add(paper.id);else bulkIds.delete(paper.id);}renderPapers();};
for(const id of ['type-filter','status-filter','tag-filter','sort-order'])$(id).onchange=renderPapers;
$('metadata-form').onsubmit=action(async event=>{
  event.preventDefault();if(!metadataPaper)return;
  const tags=$('metadata-tags').value.split(/[,，]/).map(t=>t.trim()).filter(Boolean);
  await api('/api/papers/'+metadataPaper.id+'/metadata',{method:'PATCH',body:JSON.stringify({title:$('metadata-title').value,tags})});
  $('metadata-dialog').close();await loadPapers();
});
$('close-metadata').onclick=()=>$('metadata-dialog').close();
$('rename-session').onclick=action(async()=>{
  if(!sessionId)return;const title=prompt('输入会话名称（最多 100 字）');if(!title?.trim())return;
  await api('/api/sessions/'+sessionId,{method:'PATCH',body:JSON.stringify({title:title.trim()})});await loadSessions();
});
$('stop-generation').onclick=action(async()=>{
  const job=turns.find(t=>pending(t)&&!t.external);if(!job)return;
  await api('/api/jobs/'+job.id+'/stop',{method:'POST'});notify('正在停止本轮生成…');
});
$('search-form').onsubmit=action(async event=>{
  event.preventDefault();$('search-results').replaceChildren(el('p','','正在检索…'));
  const ids=[...bulkIds];if(!ids.length)throw new Error('请勾选已索引文献。');
  const result=await api('/api/search',{method:'POST',body:JSON.stringify({document_ids:ids,query:$('search-query').value,
    method:$('search-method').value,lexical_query:$('search-lexical').value.trim()||null})});
  $('search-results').replaceChildren(...result.results.map(row=>{
    const details=el('details','search-hit');details.append(el('summary','','#'+row.rank+' · '+row.title+(row.page_number?' · 第 '+row.page_number+' 页':'')),
      el('pre','source-text',row.text),el('p','metrics-note','BM25 排名 '+(row.bm25_rank??'—')+' · Dense 排名 '+(row.dense_rank??'—')));return details;
  }));
});
$('chat-view').addEventListener('click',action(async event=>{
  if(event.target.closest('#welcome-library')){setView('library');await Promise.all([loadPapers(),loadLibraryJobs()]);}
}));
$('scope-search').oninput=renderScope;
document.querySelector('.scope-picker').addEventListener('toggle',updateSourceSummary);

// Persist only non-secret parsing preferences; model credentials stay in memory.
const ingestionFields=['parse-backend','parse-ocr','parse-language','parse-max-pages','parse-max-blocks',
  'chunk-strategy','chunk-tokens','chunk-chars','chunk-limit'];
try{
  const previous=JSON.parse(localStorage.getItem('research-rag-ingestion')||'{}');
  for(const id of ingestionFields){
    const field=$(id);
    if(previous[id]!==undefined){if(field.type==='checkbox')field.checked=previous[id]===true;else field.value=previous[id];}
    field.addEventListener('change',()=>{
      const values=Object.fromEntries(ingestionFields.map(key=>[key,$(key).type==='checkbox'?$(key).checked:$(key).value]));
      localStorage.setItem('research-rag-ingestion',JSON.stringify(values));
    });
  }
}catch{localStorage.removeItem('research-rag-ingestion');}
