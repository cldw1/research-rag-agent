"""Application service reused by the chat page and offline integration tests."""

from src.agent.research_agent import ResearchAgent
from src.storage.artifacts import StorageError
from src.llm.control import GenerationCancelled
from src.retrieval.session import RetrievalSession
from src.generation.answer_policy import policy_version


class ResearchChatService:
    def __init__(self, conversations):
        self.conversations = conversations

    def ask(self, conversation_id, question, provider, retriever, request_id, *, resume_run_id=None,
            retry_unknown=False, **options):
        from src.storage.run_checkpoints import RunCheckpoint
        from src.llm.provider import ModelError
        checkpoint = None
        try:
            if type(retry_unknown) is not bool:
                raise ModelError('invalid_resume_policy', 'Retry policy must be a boolean')
            if resume_run_id:
                checkpoint = RunCheckpoint(self.conversations.documents.root / 'agent_runs', resume_run_id, resume=True)
                state = checkpoint.state
                identity = state.get('identity', {})
                if (identity.get('conversation_id') != conversation_id or identity.get('question') != question
                        or identity.get('model_config') != provider.config.to_dict() or state.get('committed')):
                    raise ModelError('checkpoint_mismatch', 'Checkpoint question, conversation or model changed')
                current = self.conversations.details(conversation_id, require_active=True)
                if identity.get('document_bindings') != {d['document_id']:d['index_id'] for d in current['documents']}:
                    raise ModelError('checkpoint_mismatch', '会话论文范围已变更，无法沿用原任务的断点；请重新提问')
                if any(c['status'] in ('running','unknown') for c in state.get('calls', [])) and not retry_unknown:
                    raise ModelError('checkpoint_unknown_call', 'Resume must explicitly allow retry of unconfirmed steps')
                self.conversations.interrupt_for_resume(conversation_id, identity.get('turn_id'), question)
                options['agent_mode'] = 'multi'
                if options.get('adaptive_routing'):
                    from src.agent.multi_runtime import MultiAgentPolicy
                    options['multi_agent_policy'] = MultiAgentPolicy(**state['policy'])
            return self._ask(conversation_id, question, provider, retriever, request_id,
                             checkpoint=checkpoint, retry_unknown=retry_unknown, **options)
        finally:
            if checkpoint:
                checkpoint.release()

    def _ask(self, conversation_id, question, provider, retriever, request_id, *, cancellation=None, on_event=None,
            retry_policy=None, answer_policy='legacy', query_rewrite_policy=None,
            agent_mode='single', provider_factory=None, multi_agent_policy=None, memory_policy=None,
            checkpoint=None, retry_unknown=False, single_agent_limits=None, single_agent_body_only=False,
            rerank_policy=None, reranker=None, adaptive_routing=False, retriever_factory=None, document_reading=False):
        policy_version(answer_policy)  # Reject invalid choices before creating a turn.
        from src.agent.multi_runtime import MultiAgentPolicy, select_agent_mode
        multi_policy = multi_agent_policy or MultiAgentPolicy()
        decision = None
        if type(single_agent_body_only) is not bool:
            raise ValueError('Invalid single-agent body-search setting')
        if single_agent_limits is not None:
            allowed = {'max_rounds':(2,5),'max_tool_calls':(1,2)}
            if (not isinstance(single_agent_limits,dict) or set(single_agent_limits)-set(allowed)
                    or any(type(v) is not int or not allowed[k][0] <= v <= allowed[k][1] for k,v in single_agent_limits.items())):
                raise ValueError('Invalid single-agent evaluation limits')
        if cancellation:
            cancellation.check()
        details = self.conversations.details(conversation_id, require_active=True)
        expected = {item["document_id"]: item["index_id"] for item in details["documents"]}
        from src.agent.history_tool import recall_only
        recall_route = (document_reading and single_agent_limits is None and not single_agent_body_only
                        and agent_mode == 'auto' and checkpoint is None and provider.config.supports_tools
                        and isinstance(question, str) and recall_only(question))
        if recall_route:
            from src.agent.intent_router import IntentDecision
            decision = IntentDecision('conversation_recall','single_agent','explicit_history_recall','light')
            selected_mode = 'single'
        elif adaptive_routing and agent_mode == 'auto' and checkpoint is None:
            from src.agent.intent_router import route_question
            from src.llm.provider import ModelError
            from dataclasses import replace
            if not isinstance(question, str) or not question.strip() or len(question) > 8000:
                raise ModelError('invalid_question', 'Question must contain 1–8000 characters')
            completed = [t for t in self.conversations.history(conversation_id) if t['status']=='completed'
                         and t['result'].get('agent_mode') != 'direct']
            decision = route_question(question, len(expected), completed[-1]['result'] if completed else None)
            if decision.direct:
                selected_mode = 'direct'
            elif decision.route in ('multi_agent', 'parallel_workflow'):
                eligible = (2 <= len(expected) <= multi_policy.max_documents and provider.config.supports_tools
                            and callable(provider_factory))
                selected_mode = 'multi' if eligible else 'single'
                if not eligible:
                    decision = replace(decision, route='single_agent', reason='multi_agent_unavailable')
                elif decision.route == 'parallel_workflow':
                    multi_policy = replace(multi_policy, worker_mode='workflow', max_model_calls=8)
            else:
                selected_mode = 'single'
        else:
            selected_mode = None
        if selected_mode != 'direct':
            if retriever is None:
                if not callable(retriever_factory):
                    raise ValueError('Retrieval requires a retriever')
                retriever = retriever_factory()
            if selected_mode is None:
                selected_mode = select_agent_mode(agent_mode, question, retriever, provider.config, provider_factory, multi_policy)
        if not decision and agent_mode == 'auto' and selected_mode == 'single':
            from src.retrieval.query_rewrite import needs_history
            completed = [t for t in self.conversations.history(conversation_id) if t['status']=='completed']
            if (completed and completed[-1]['result'].get('agent_mode') == 'multi' and needs_history(question)
                    and callable(provider_factory) and provider.config.supports_tools
                    and 2 <= len(details['documents']) <= multi_policy.max_documents):
                selected_mode = 'multi'
        if selected_mode != 'direct':
            actual = getattr(retriever, "document_bindings", None)
            if actual is None:
                actual = {retriever.paper_id: getattr(retriever, "index_id", None)}
            if actual != expected:
                raise StorageError("retriever_scope_mismatch", "检索器与会话的文档或索引版本不一致")
        turn_id, existing = self.conversations.begin(conversation_id, question, provider.config, request_id,
                                                    expected_bindings=expected)
        if existing is not None:
            return existing
        cancel_key = cancellation.register(lambda: self.conversations.cancel(conversation_id, turn_id)) if cancellation else None
        try:
            if selected_mode == 'direct':
                from src.agent.direct_answer import DirectAnswer
                result = DirectAnswer(provider, cancellation, on_event).run(question, decision, expected)
                self.conversations.complete(conversation_id, turn_id, result)
                return result
            history = []
            turns = self.conversations.history(conversation_id)
            for turn in turns:
                if turn["status"] != "completed":
                    continue
                old = turn["model_config"]
                previous_scope = turn['result'].get('selected_document_ids')
                scope_changed = previous_scope is not None and set(previous_scope) != set(expected)
                if scope_changed or any(old.get(key) != getattr(provider.config, key) for key in ("provider", "model", "base_url")):
                    # Keep foreign native signatures/tool exchanges in storage;
                    # send only portable user/answer text to the new model.
                    messages = [{"role": "user", "content": turn["messages"][0]["content"]},
                                {"role": "assistant", "content": turn["messages"][-1]["content"]}]
                else:
                    messages = turn["messages"]
                history.append(messages)
            if adaptive_routing and rerank_policy is not None and rerank_policy.enabled:
                from dataclasses import replace
                rerank_policy = replace(rerank_policy, adaptive=True)
            retrieval_session=RetrievalSession(retriever, rerank_policy=rerank_policy, reranker=reranker)
            from src.agent.research_memory import ResearchMemory
            memory = ResearchMemory.from_turns(expected, retriever.chunks, turns, policy=memory_policy,
                                              model=getattr(retriever, 'model', None))
            original_history = history
            if memory.policy.enabled and memory.policy.selection in ('semantic-v2', 'semantic-v3'):
                history = memory.project_history(history, question)
                if cancellation:
                    cancellation.check()
            agent_type, agent_options = ResearchAgent, {}
            if selected_mode == 'single':
                agent_options['body_search_only'] = single_agent_body_only
                agent_options['citation_guard'] = adaptive_routing or memory.policy.selection == 'semantic-v3'
                agent_options['document_reading'] = document_reading and single_agent_limits is None
                if agent_options['document_reading'] and not single_agent_body_only:
                    # Product default; explicit evaluation limits and multi-agent
                    # workers retain their controlled historical configurations.
                    agent_options['tool_schedule'] = 'evidence_first_v2'
                    # Recall from the full durable conversation, not its projected
                    # context window. Do not expose turns from a different scope.
                    agent_options['history_archive'] = [(number, turn['messages'])
                        for number, turn in enumerate(turns, 1) if turn['status'] == 'completed'
                        and set(turn['result'].get('selected_document_ids') or ()) == set(expected)]
            if selected_mode == 'multi':
                from src.agent.multi_research import MultiResearchAgent
                agent_type = MultiResearchAgent
                from src.storage.run_checkpoints import implementation_fingerprint
                from src.storage.artifacts import fingerprint
                from dataclasses import asdict
                agent_options = dict(provider_factory=provider_factory, policy=multi_policy,
                    checkpoint_dir=self.conversations.documents.root / 'agent_runs',
                    checkpoint=checkpoint, retry_unknown=retry_unknown, hold_checkpoint=True,
                    run_identity={'conversation_id': conversation_id, 'turn_id': turn_id,
                                  'question': question, 'history': fingerprint(original_history), 'memory': fingerprint(memory.to_dict()),
                                  'memory_policy': asdict(memory.policy), 'citations': fingerprint(self.conversations.sources(conversation_id)),
                                  'code': implementation_fingerprint(), 'answer_policy': answer_policy,
                                  'rewrite_policy': repr(query_rewrite_policy),
                                  'rerank_policy': repr(rerank_policy),
                                  'corpus': fingerprint(retriever.chunks),
                                  'document_bindings': expected, 'model_config': provider.config.to_dict()})
                if memory.policy.enabled and memory.policy.selection in ('semantic-v2', 'semantic-v3'):
                    agent_options['run_identity']['projected_history'] = fingerprint(history)
            agent = agent_type(provider, retrieval_session, sources=self.conversations.sources(conversation_id),
                               answer_policy=answer_policy, query_rewrite_policy=query_rewrite_policy,
                               research_memory=memory, **agent_options)
            if selected_mode == 'single' and single_agent_limits:
                for name, value in single_agent_limits.items():
                    setattr(agent, name, value)
            result = agent.run(question, history, cancellation=cancellation, on_event=on_event)
            if selected_mode == 'single' and retry_policy and retry_policy.enabled and result.get('citation_guard', {}).get('status') != 'abstained' and result.get('answer_kind') != 'conversation_recall':
                from src.agent.evidence_retry import apply_evidence_retry
                result = apply_evidence_retry(agent, result, history, retry_policy)
            if cancellation:
                cancellation.check()
            result['agent_mode'] = selected_mode
            if decision:
                result['intent_routing'] = decision.to_dict()
            result['document_bindings'] = expected
            result['retrieval_settings']=retrieval_session.snapshot()
            for settings in result.get('worker_retrieval_settings', []):
                result['retrieval_settings']['body_searches'].extend(settings.get('body_searches', []))
            memory.update(question, result)
            result['research_memory'] = memory.to_dict()
            result['memory_stats'] = memory.stats()
            self.conversations.complete(conversation_id, turn_id, result)
            if selected_mode == 'multi':
                try:
                    agent.runtime.committed()
                except OSError:
                    # The SQL answer has already committed. A diagnostic write
                    # failure must not turn it into a failed generation.
                    result['checkpoint_warning'] = 'commit_metadata_write_failed'
            return result
        except Exception as exc:
            if cancellation and cancellation.event.is_set():
                self.conversations.cancel(conversation_id, turn_id)
                raise GenerationCancelled() from None
            self.conversations.fail(conversation_id, turn_id, getattr(exc, "code", "generation_failed"))
            raise
        finally:
            if cancellation:
                cancellation.unregister(cancel_key)
            runtime = getattr(locals().get('agent'), 'runtime', None)
            if runtime and runtime.checkpoint:
                runtime.checkpoint.release()
