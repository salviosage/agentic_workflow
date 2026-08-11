import inspect 
import datetime
from typing import (Any, Callable, Optional, Union, Literal,TypeAlias,get_type_hints, get_origin,get_args)
from functools import wraps
from openai.types.chat.chat_competion_message_tool_call import ChatCompletionMessageToolCall

ToolCall: TypeAlias = ChatCompletionMessageToolCall

class Tool:
    def __init__(
        self,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None
    ):
        self.func = func
        self.name= name or func.__name__
        self.description = description or inspect.getdoc(func) or "No description provided."
        self.signature = inspect.signature(func,eval_str=True)
        self.type_hints = get_type_hints(func)

        self.parameters = [
            self._build_parameter_schema(key, param)
            for key, params in self.signature.parameters
            ]

    def _build_parameter_schema(self, name:str, param: inspect.Parameter) -> dict:
        """
        Build a schema for a single parameter based on its type hint and default value.

        Args:
            name (str): The name of the parameter.
            param (inspect.Parameter): The parameter object from the function signature.
        
        """

        param_type = self.type_hints.get(name,str)
        schema = self._infer_schema_from_type(param_type)
        return {
            "name": name,
            "schema": schema,
            "required": param.default is inspect.Parameter.empty,
        }
    
    def _infer_schema_from_type(self,typ: Any) -> dict:
        """
        Infer a JSON schema from a Python type hint.

        Args:
            typ (Any): The Python type hint.
        
        Returns:
            dict: A JSON schema representation of the type.
        """
        origin = get_origin(typ)
        args = get_args(typ)


         # Handle Literal (enums)
        if origin is Literal:
            return {
                "type": "string",
                "enum": list(get_args(typ))
            }

        if origin is Union:
            # Handle Optional types (Union with NoneType)
            non_none_types = [arg for arg in args if arg is not type(None)]
            if len(non_none_types) == 1:
                return self._infer_schema_from_type(non_none_types[0])
            else:
                return {"anyOf": [self._infer_schema_from_type(arg) for arg in non_none_types]}
        elif origin is list or origin is List:
            return {
                "type": "array",
                "items": self._infer_schema_from_type(args[0]) if args else {}
            }
        elif origin is dict or origin is Dict:
            return {
                "type": "object",
                "additionalProperties": self._infer_schema_from_type(args[1]) if len(args) > 1 else {}
            }
        elif isinstance(typ, type):
            if issubclass(typ, str):
                return {"type": "string"}
            elif issubclass(typ, int):
                return {"type": "integer"}
            elif issubclass(typ, float):
                return {"type": "number"}
            elif issubclass(typ, bool):
                return {"type": "boolean"}
            elif issubclass(typ, datetime.datetime) or issubclass(typ, datetime.date):
                return {"type": "string", "format": "date-time"}
            else:
                return {"type": "object"}  # Fallback for custom classes
        else:
            return {"type": "string"}  # Fallback for unknown types

    def dict(self) -> dict:
        """
        Convert the Tool instance into a dictionary representation.

        Returns:
            dict: A dictionary containing the tool's name, description, and parameters.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        param["name"]: param["schema"] for param in self.parameters
                    },
                    "required": [param["name"] for param in self.parameters if param["required"]],
                    "additionalProperties": False
                }   
            }
        }
    def __call__(self, *args, **kwargs):
        """
        Call the underlying function with the provided arguments.

        Args:
            *args: Positional arguments to pass to the function.
            **kwargs: Keyword arguments to pass to the function.

        Returns:
            Any: The result of the function call.
        """
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:
        """
        Return a string representation of the Tool instance.

        Returns:
            str: A string describing the tool, including its name and parameters.
        """
        return f"<Tool name={self.name} params={[p['name'] for p in self.parameters]}>"

    @classmethod
    def from_func(cls,func:Callable):
        return cls(func)

def tool(func: Callable | None = None, *, name:str=None, description:str=None):
    """
    Decorator to convert a function into a Tool instance.

    Args:
        func (Callable): The function to be converted into a Tool.
        name (str, optional): The name of the tool. Defaults to the function's name.
        description (str, optional): A description of the tool. Defaults to the function's docstring.

    Returns:
        Tool: An instance of the Tool class wrapping the provided function.
    """
    def wrapper(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            return f(*args, **kwargs)
        return Tool(func=f, name=name, description=description)
    
     # @tool ou @tool(name="foo")
    return wrapper(func) if func else wrapper

