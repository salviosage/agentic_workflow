import datetime
import inspect
import types

from typing import (
    Any,
    Callable,
    Literal,
    Optional,
    TypeAlias,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# ChatCompletionMessageToolCall is the OpenAI SDK object representing a tool
# call requested by the model.
#
# We alias it to "ToolCall" to avoid repeating the long OpenAI class name
# throughout the rest of the application.
#
# Example:
#
#     tool_call: ToolCall
#
ToolCall: TypeAlias = ChatCompletionMessageToolCall


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

class Tool:
    """
    Wraps a normal Python function and exposes metadata that can be used
    as an LLM/OpenAI function tool.

    The Tool class is responsible for:

    1. Keeping a reference to the original Python function.
    2. Reading the function's name and documentation.
    3. Inspecting its parameters and type hints.
    4. Converting Python type hints into JSON Schema.
    5. Producing a tool definition that can be sent to an LLM.
    6. Remaining callable like the original Python function.

    Example:

        def get_weather(city: str, days: int = 1):
            '''Get weather information for a city.'''
            ...

        weather_tool = Tool(get_weather)

        weather_tool.to_dict()

    Expected output:

        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather information for a city.",
                "parameters": ...
            }
        }
    """

    def __init__(
        self,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ):
        """
        Create a Tool from a Python callable.

        Args:
            func:
                The Python function that this Tool wraps.

            name:
                Optional name exposed to the LLM.
                If omitted, func.__name__ is used.

            description:
                Optional description exposed to the LLM.
                If omitted, the function's docstring is used.

        The constructor also inspects the function signature and generates
        an internal representation of all its parameters.

        Example:

            def search(query: str, limit: int = 10):
                '''Search for documents.'''
                ...

            tool = Tool(search)

        The resulting object approximately contains:

            tool.name == "search"
            tool.description == "Search for documents."

            tool.parameters == [
                {
                    "name": "query",
                    "schema": {"type": "string"},
                    "required": True
                },
                {
                    "name": "limit",
                    "schema": {"type": "integer"},
                    "required": False
                }
            ]
        """

        # Keep a reference to the original function.
        #
        # This is important because Tool.__call__ later executes this function.
        self.func = func

        # Use the explicitly supplied tool name when provided.
        # Otherwise fall back to the Python function's own name.
        #
        # Example:
        #
        #     Tool(search)
        #         -> "search"
        #
        #     Tool(search, name="document_search")
        #         -> "document_search"
        #
        self.name = name or func.__name__

        # Tool descriptions are useful because an LLM uses them to decide
        # when a tool should be called.
        #
        # Priority:
        #
        # 1. Explicit description supplied by developer
        # 2. Function docstring
        # 3. Generic fallback
        #
        self.description = (
            description
            or inspect.getdoc(func)
            or f"Call the {self.name} function."
        )

        # Inspect the function signature.
        #
        # Example:
        #
        #     def search(query: str, limit: int = 10):
        #
        # inspect.signature(search) represents:
        #
        #     (query: str, limit: int = 10)
        #
        # eval_str=True attempts to resolve annotations stored as strings.
        self.signature = inspect.signature(
            func,
            eval_str=True,
        )

        # Resolve all type annotations on the function.
        #
        # Example:
        #
        #     def search(query: str, limit: int) -> list[str]:
        #
        # produces approximately:
        #
        #     {
        #         "query": str,
        #         "limit": int,
        #         "return": list[str]
        #     }
        #
        self.type_hints = get_type_hints(func)

        # Build JSON-schema-compatible metadata for every function parameter.
        #
        # self.signature.parameters is dictionary-like:
        #
        #     {
        #         "query": Parameter(...),
        #         "limit": Parameter(...)
        #     }
        #
        # We call _build_parameter_schema once for every parameter.
        self.parameters = [
            self._build_parameter_schema(name, param)
            for name, param in self.signature.parameters.items()
        ]

    # -----------------------------------------------------------------------
    # Parameter schema generation
    # -----------------------------------------------------------------------

    def _build_parameter_schema(
        self,
        name: str,
        param: inspect.Parameter,
    ) -> dict:
        """
        Convert one Python function parameter into internal schema metadata.

        Args:
            name:
                Name of the function parameter.

            param:
                inspect.Parameter describing the parameter's default value,
                parameter kind, etc.

        Returns:
            A dictionary containing:

            {
                "name": <parameter name>,
                "schema": <JSON Schema describing its type>,
                "required": <whether the caller must supply it>
            }

        Example:

            Given:

                def search(query: str, limit: int = 10):
                    ...

            For "query":

                {
                    "name": "query",
                    "schema": {"type": "string"},
                    "required": True
                }

            For "limit":

                {
                    "name": "limit",
                    "schema": {"type": "integer"},
                    "required": False
                }
        """

        # Retrieve the type hint for this parameter.
        #
        # If no annotation was provided, assume string.
        #
        # Example:
        #
        #     def search(query):
        #
        # becomes:
        #
        #     query -> str
        #
        param_type = self.type_hints.get(name, str)

        # Translate the Python type into JSON Schema.
        #
        # Example:
        #
        #     str        -> {"type": "string"}
        #     int        -> {"type": "integer"}
        #     list[str]  -> {"type": "array", ...}
        #
        schema = self._infer_schema_from_type(param_type)

        return {
            "name": name,
            "schema": schema,

            # A Python parameter is required when it has no default value.
            #
            # Example:
            #
            #     def foo(a, b=10):
            #
            # a -> required
            # b -> optional
            #
            "required": param.default is inspect.Parameter.empty,
        }

    # -----------------------------------------------------------------------
    # Python type -> JSON Schema conversion
    # -----------------------------------------------------------------------

    def _infer_schema_from_type(
        self,
        typ: Any,
    ) -> dict:
        """
        Convert a Python type annotation into JSON Schema.

        The method is recursive, allowing nested structures such as:

            list[str]

            dict[str, int]

            list[dict[str, int]]

            str | int | None

        Args:
            typ:
                A Python type annotation.

        Returns:
            A dictionary representing the corresponding JSON Schema.

        Examples:

            str

            returns:

                {"type": "string"}


            int

            returns:

                {"type": "integer"}


            list[str]

            returns:

                {
                    "type": "array",
                    "items": {"type": "string"}
                }


            Literal["celsius", "fahrenheit"]

            returns:

                {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"]
                }
        """

        # get_origin() tells us the outer/container type.
        #
        # Examples:
        #
        #     get_origin(list[str]) -> list
        #
        #     get_origin(dict[str, int]) -> dict
        #
        #     get_origin(Literal["a", "b"]) -> Literal
        #
        origin = get_origin(typ)

        # get_args() gives us the inner types/values.
        #
        # Examples:
        #
        #     get_args(list[str])
        #         -> (str,)
        #
        #     get_args(dict[str, int])
        #         -> (str, int)
        #
        #     get_args(Literal["a", "b"])
        #         -> ("a", "b")
        #
        args = get_args(typ)

        # -------------------------------------------------------------------
        # None
        # -------------------------------------------------------------------

        # Explicitly represent Python None as JSON null.
        #
        # This becomes useful when processing:
        #
        #     str | None
        #
        if typ is type(None):
            return {"type": "null"}

        # -------------------------------------------------------------------
        # Literal
        # -------------------------------------------------------------------

        # Literal is typically used when only specific values are allowed.
        #
        # Example:
        #
        #     Literal["celsius", "fahrenheit"]
        #
        # becomes:
        #
        #     {
        #         "type": "string",
        #         "enum": ["celsius", "fahrenheit"]
        #     }
        #
        if origin is Literal:
            values = list(args)

            # Defensive fallback in case a Literal somehow has no values.
            if not values:
                return {}

            # Determine the schema type from the first literal value.
            #
            # This is better than always assuming Literal values are strings.
            #
            # Example:
            #
            #     Literal[1, 2, 3]
            #
            # should produce:
            #
            #     {
            #         "type": "integer",
            #         "enum": [1, 2, 3]
            #     }
            #
            schema = self._infer_schema_from_type(
                type(values[0])
            )

            schema["enum"] = values

            return schema

        # -------------------------------------------------------------------
        # Union / modern | syntax
        # -------------------------------------------------------------------

        # Handle both:
        #
        #     Union[str, int]
        #
        # and:
        #
        #     str | int
        #
        # Python represents the second form using types.UnionType.
        #
        if origin in (Union, types.UnionType):
            return {
                "anyOf": [
                    self._infer_schema_from_type(arg)
                    for arg in args
                ]
            }

        # Example:
        #
        #     str | int
        #
        # becomes:
        #
        #     {
        #         "anyOf": [
        #             {"type": "string"},
        #             {"type": "integer"}
        #         ]
        #     }
        #
        # And:
        #
        #     str | None
        #
        # becomes:
        #
        #     {
        #         "anyOf": [
        #             {"type": "string"},
        #             {"type": "null"}
        #         ]
        #     }

        # -------------------------------------------------------------------
        # List
        # -------------------------------------------------------------------

        if origin is list:
            return {
                "type": "array",

                # If the list has a declared item type:
                #
                #     list[str]
                #
                # recursively generate:
                #
                #     {"type": "string"}
                #
                # If no item type exists, use an unrestricted schema.
                "items": (
                    self._infer_schema_from_type(args[0])
                    if args
                    else {}
                ),
            }

        # Example:
        #
        #     list[int]
        #
        # returns:
        #
        #     {
        #         "type": "array",
        #         "items": {
        #             "type": "integer"
        #         }
        #     }

        # -------------------------------------------------------------------
        # Dictionary
        # -------------------------------------------------------------------

        if origin is dict:
            return {
                "type": "object",

                # For:
                #
                #     dict[str, int]
                #
                # args are:
                #
                #     (str, int)
                #
                # The second item represents dictionary value types.
                #
                # Therefore arbitrary keys are allowed, but their values
                # should follow the generated schema.
                #
                "additionalProperties": (
                    self._infer_schema_from_type(args[1])
                    if len(args) > 1
                    else {}
                ),
            }

        # Example:
        #
        #     dict[str, int]
        #
        # returns:
        #
        #     {
        #         "type": "object",
        #         "additionalProperties": {
        #             "type": "integer"
        #         }
        #     }

        # -------------------------------------------------------------------
        # Normal Python classes / primitive types
        # -------------------------------------------------------------------

        if isinstance(typ, type):

            # bool MUST be checked before int.
            #
            # In Python:
            #
            #     issubclass(bool, int) == True
            #
            # So checking int first would incorrectly classify bool as integer.
            if issubclass(typ, bool):
                return {"type": "boolean"}

            if issubclass(typ, str):
                return {"type": "string"}

            if issubclass(typ, int):
                return {"type": "integer"}

            if issubclass(typ, float):
                return {"type": "number"}

            # datetime.datetime must be checked before datetime.date because
            # datetime.datetime is itself a subclass of datetime.date.
            if issubclass(typ, datetime.datetime):
                return {
                    "type": "string",
                    "format": "date-time",
                }

            if issubclass(typ, datetime.date):
                return {
                    "type": "string",
                    "format": "date",
                }

            # Custom Python classes are currently treated as generic objects.
            #
            # Example:
            #
            #     class Customer:
            #         ...
            #
            # becomes:
            #
            #     {"type": "object"}
            #
            # A future enhancement could inspect dataclasses, TypedDicts,
            # or Pydantic models to build their nested property schemas.
            return {"type": "object"}

        # Unknown/unhandled annotations fall back to string.
        #
        # This keeps schema generation from failing for annotations that
        # this lightweight implementation does not yet understand.
        return {"type": "string"}

    # -----------------------------------------------------------------------
    # OpenAI-compatible representation
    # -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Convert this Tool into an OpenAI-style function tool definition.

        Returns:
            A dictionary describing:

            - tool type
            - function name
            - function description
            - allowed arguments
            - argument types
            - required arguments

        Example:

            def search(query: str, limit: int = 10):
                '''Search documents.'''
                ...

        may produce:

            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search documents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string"
                            },
                            "limit": {
                                "type": "integer"
                            }
                        },
                        "required": ["query"],
                        "additionalProperties": False
                    }
                }
            }
        """

        return {
            "type": "function",

            "function": {
                "name": self.name,
                "description": self.description,

                # Function arguments are represented as one JSON object.
                "parameters": {
                    "type": "object",

                    # Convert our internal parameter list:
                    #
                    #     [
                    #         {
                    #             "name": "city",
                    #             "schema": {"type": "string"}
                    #         }
                    #     ]
                    #
                    # into JSON Schema properties:
                    #
                    #     {
                    #         "city": {
                    #             "type": "string"
                    #         }
                    #     }
                    #
                    "properties": {
                        param["name"]: param["schema"]
                        for param in self.parameters
                    },

                    # Include only parameters without Python default values.
                    #
                    # Example:
                    #
                    #     def foo(a: str, b: int = 5):
                    #
                    # becomes:
                    #
                    #     "required": ["a"]
                    #
                    "required": [
                        param["name"]
                        for param in self.parameters
                        if param["required"]
                    ],

                    # Reject tool arguments that aren't declared by the
                    # function schema.
                    #
                    # If the function accepts:
                    #
                    #     city
                    #     days
                    #
                    # the model should not invent:
                    #
                    #     timezone
                    #
                    "additionalProperties": False,
                },
            },
        }

    # -----------------------------------------------------------------------
    # Function execution
    # -----------------------------------------------------------------------

    def __call__(
        self,
        *args,
        **kwargs,
    ) -> Any:
        """
        Execute the original Python function.

        Defining __call__ makes Tool instances behave like functions.

        Example:

            def add(a: int, b: int):
                return a + b

            add_tool = Tool(add)

            result = add_tool(2, 3)

        Python internally performs approximately:

            add_tool.__call__(2, 3)

        which then calls:

            self.func(2, 3)

        Returns:
            Whatever value the original Python function returns.
        """

        return self.func(*args, **kwargs)

    # -----------------------------------------------------------------------
    # Debugging representation
    # -----------------------------------------------------------------------

    def __repr__(self) -> str:
        """
        Return a compact developer-friendly representation of this Tool.

        Example:

            <Tool name=search params=['query', 'limit']>

        This is useful when inspecting Tool objects in logs, debuggers,
        interactive Python sessions, or lists.
        """

        params = [
            param["name"]
            for param in self.parameters
        ]

        return (
            f"<Tool name={self.name} "
            f"params={params}>"
        )

    # -----------------------------------------------------------------------
    # Alternative constructor
    # -----------------------------------------------------------------------

    @classmethod
    def from_func(
        cls,
        func: Callable,
    ) -> "Tool":
        """
        Create a Tool directly from a function.

        This is an alternative to:

            Tool(my_function)

        Example:

            search_tool = Tool.from_func(search)

        Args:
            func:
                Python function to wrap.

        Returns:
            A new Tool instance wrapping func.
        """

        return cls(func)


# ---------------------------------------------------------------------------
# @tool decorator
# ---------------------------------------------------------------------------

def tool(
    func: Callable | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
):
    """
    Decorator that converts a normal Python function into a Tool.

    Supports both decorator styles.

    Style 1:

        @tool
        def search(query: str):
            ...

    Style 2:

        @tool(
            name="document_search",
            description="Search internal documents."
        )
        def search(query: str):
            ...

    In both cases, the decorated variable becomes a Tool instance rather
    than the original raw function.

    Because Tool implements __call__, the decorated tool can still be
    called like a regular function.

    Example:

        @tool
        def add(a: int, b: int):
            return a + b

        add(2, 3)

    Returns:
        Either:

        - A Tool immediately when used as @tool

        OR

        - A decorator function when used as @tool(...)
    """

    def wrapper(
        f: Callable,
    ) -> Tool:
        """
        Receive the function being decorated and convert it into a Tool.

        The outer `tool()` function stores optional configuration such as
        name and description. Python later passes the actual decorated
        function into this wrapper.
        """

        return Tool(
            func=f,
            name=name,
            description=description,
        )

    # There are two possible execution paths.
    #
    # -----------------------------------------------------------------------
    # Case 1: @tool
    # -----------------------------------------------------------------------
    #
    # Python effectively does:
    #
    #     search = tool(search)
    #
    # Therefore func contains the actual function and we can immediately
    # wrap it.
    #
    #
    # -----------------------------------------------------------------------
    # Case 2: @tool(name="search")
    # -----------------------------------------------------------------------
    #
    # Python first evaluates:
    #
    #     decorator = tool(name="search")
    #
    # At this point func is None because the decorated function has not yet
    # been passed in.
    #
    # Therefore we return `wrapper`.
    #
    # Python then effectively does:
    #
    #     search = wrapper(search)
    #
    # which returns the Tool instance.
    #
    return (
        wrapper(func)
        if func is not None
        else wrapper
    )
