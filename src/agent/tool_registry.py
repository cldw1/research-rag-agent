"""Explicit tool registration, strict arguments, and scoped dispatch."""
import json
from copy import deepcopy

from src.llm.provider import ModelError


class ToolRegistry:
    def __init__(self, schemas, handlers, allowed_paper_ids, *, body_search_only=False, scope_id=None):
        self._schemas = {s['function']['name']: deepcopy(s) for s in schemas}
        self._handlers = dict(handlers)
        if set(self._schemas) != set(self._handlers) or len(self._schemas) != len(schemas):
            raise ValueError('Tool schemas and handlers must match exactly')
        self.allowed_paper_ids = frozenset(allowed_paper_ids)
        self.body_search_only, self.scope_id = body_search_only, scope_id

    @property
    def schemas(self):
        return [deepcopy(s) for s in self._schemas.values()]

    def execute(self, call):
        try:
            arguments = json.loads(call.arguments)
        except (ValueError, TypeError):
            raise ModelError('invalid_tool_arguments', '工具参数不是有效 JSON') from None
        if call.name not in self._schemas:
            if self.body_search_only and call.name == 'get_paper_outline':
                raise ModelError('body_search_policy_violation', '此路径仅允许正文检索')
            raise ModelError('unknown_tool', '请求的工具未注册')
        params = self._schemas[call.name]['function']['parameters']
        if not isinstance(arguments, dict) or set(arguments) != set(params['properties']):
            raise ModelError('invalid_tool_arguments', '工具参数字段不符合要求')
        if not isinstance(arguments['paper_id'], str) or arguments['paper_id'] not in self.allowed_paper_ids:
            raise ModelError('document_scope_violation', '工具不能访问当前文档以外的数据')
        if self.body_search_only and (call.name != 'search_research_paper' or arguments['paper_id'] != self.scope_id):
            raise ModelError('body_search_policy_violation', '此路径仅允许完整授权范围内的正文检索')
        for key, schema in params['properties'].items():
            value = arguments[key]
            if schema['type'] == 'string':
                valid = isinstance(value, str) and bool(value.strip()) and len(value) <= schema.get('maxLength', 2000)
            elif schema['type'] == 'integer':
                valid = type(value) is int and schema.get('minimum', 0) <= value <= schema.get('maximum', 100000)
            else:
                raise ValueError('Unsupported tool parameter type')
            if not valid:
                raise ModelError('invalid_tool_arguments', '工具参数长度、类型或范围无效')
        return self._handlers[call.name](**arguments)
