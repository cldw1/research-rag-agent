"""Public error messages from internal codes, never SDK exception text."""

MESSAGES = {
    'embedding_unavailable': '检索模型未就绪，请检查本地模型缓存及运行设备，或先执行模型准备脚本。',
    'model_mismatch': '所选论文的索引与检索模型不匹配，请在论文库重建索引或切回原模型。',
    'context_budget_exceeded': '本轮输入超过上下文预算，请减少问答文献范围，或在模型与检索设置中增加上下文预算。',
    'model_connection': '无法连接模型服务，请检查网络、代理和模型服务地址后重试。',
    'model_timeout': '模型请求超时，请稍后重试，或缩小本轮问题范围。',
    'missing_key': '尚未配置模型 API Key，请打开模型与检索设置进行配置。',
    'provider_error': '模型服务返回错误，请检查 API Key、账户余额及所选模型是否可用。',
    'target_unavailable': '无法校验模型服务地址，请检查域名和网络。',
    'no_evidence': '没有取得可用的论文正文证据，请检查文献索引，或换一个更具体的问题。',
    'workspace_restarted': '服务已重启，本轮任务未完成，请重新提交问题。',
    'lease_expired': '本轮任务已中断，请重新提交问题。',
    'generation_cancelled': '本轮生成已停止，未保存部分回答。',
    'conversation_index_changed': '论文索引已经更新，请基于当前索引新建会话。',
    'agent_round_limit': '本轮已达到工具调用轮数上限，未完成回答，请缩小问题范围后重试。',
    'agent_budget_exceeded': '本轮已达到模型调用预算，未完成回答，请缩小比较范围后重试。',
    'agent_deadline': '本轮任务超过执行时间限制，请缩小问题范围后重试。',
    'incomplete_stream': '模型输出未完整接收，本轮未保存为完整回答，请重新提交。',
    'incomplete_response': '模型响应不完整，本轮未保存为完整回答，请重新提交。',
    'generation_failed': '本轮任务失败，请检查模型配置后重新提交问题。',
}


def turn_error(code, status):
    if code in MESSAGES:
        return code, MESSAGES[code]
    if status == 'cancelled':
        return 'generation_cancelled', MESSAGES['generation_cancelled']
    if status == 'interrupted':
        return 'workspace_restarted', MESSAGES['workspace_restarted']
    return 'generation_failed', MESSAGES['generation_failed']
