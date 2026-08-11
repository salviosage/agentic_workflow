from pydantic import BaseModel
from typing import Optional , Union, List, Dict, Literal

from tooling import ToolCall

class BaseMessage(BaseModel):
    role:str
    content: Optional[str] = ""

    def dict(self) ->Dict:
        return dict(self)

class SystemMessage(BaseMessage):
    role: Literal["system"] = "system"

class UserMessage(BaseMessage):
    role: Literal["user"] = "user"

class ToolMessage(BaseMessage):
    role: Literal["tool"] = "tool"
    name: str
    content: str = ""
    tool_call_id: str

class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int =0
    total_tokens: int =0

class AIMessage(BaseMessage):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = ""
    tool_calls: Optional[list[ToolCall]] = None
    token_usage: Optional[TokenUsage] = None
