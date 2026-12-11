"""Load the unchanged Python BFCL scoring functions directly from the registered Git blobs."""
import ast
import hashlib
import json
import re
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REFERENCE = Path(__file__).resolve().parent/"reference"
BLOBS = {
    "ast_checker.py":"160fd75cfc8b2b7ef9f83a244f81da0fe0244e39",
    "eval_runner.py":"2d5c41aac41cd2f1caedf741fb01dfdfd57b1990",
    "bfcl_utils.py":"552a10f36ec10840773f75e50fed01ca19b4bfc6",
    "enums.py":"7400315f045419d4a8a28525f3999c1844f5e9af",
    "openai_completion.py":"357584f8dbfb1161c4f5b0aa4a3b024dbe38120b",
}
MODEL_LABEL = "openai-tools"
SOURCES = {}
def tree(name):
    data=(REFERENCE/name).read_bytes()
    if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=BLOBS[name]:
        raise RuntimeError(f"pinned BFCL source digest mismatch: {name}")
    SOURCES[name]=hashlib.sha256(data).hexdigest()
    return ast.parse(data,filename=name).body

def load_nodes(name, nodes, env):
    # Only source from the pinned Git blobs is compiled. Model outputs remain JSON data.
    exec(compile(ast.Module(body=nodes,type_ignores=[]),name,"exec"),env)

def load():
    env={"Enum":Enum, "Any":Any, "BaseHandler":object, "json":json, "re":re,
         "MODEL_CONFIG_MAPPING":{MODEL_LABEL:SimpleNamespace(underscore_to_dot=True)}}
    name="enums.py"
    load_nodes(name,[n for n in tree(name) if isinstance(n,ast.ClassDef)],env)
    name="ast_checker.py"
    load_nodes(name,[n for n in tree(name) if isinstance(n,(ast.FunctionDef,ast.Assign))],env)
    for name,names in (("bfcl_utils.py",{"is_function_calling_format_output","is_empty_output"}),
                       ("eval_runner.py",{"_evaluate_single_relevance_entry","_evaluate_single_ast_entry"})):
        chosen=[n for n in tree(name) if isinstance(n,ast.FunctionDef) and n.name in names]
        if len(chosen)!=len(names): raise RuntimeError("pinned function missing")
        load_nodes(name,chosen,env)
    name="openai_completion.py"
    handler=next(n for n in tree(name) if isinstance(n,ast.ClassDef) and n.name=="OpenAICompletionsHandler")
    names={"decode_ast","_parse_query_response_FC"}
    methods=[m for m in handler.body if isinstance(m,ast.FunctionDef) and m.name in names]
    if len(methods)!=2: raise RuntimeError("pinned handler methods missing")
    load_nodes(name,methods,env)
    return SimpleNamespace(**{k:v for k,v in env.items() if k!="__builtins__"})

up=load()
handler=type("FCHandler",(),{"is_fc_model":True,"decode_ast":up.decode_ast,"parse":up._parse_query_response_FC})()

def api_object(raw):
    choice=raw["choices"][0]
    msg=choice["message"]
    calls=msg.get("tool_calls")
    if calls is not None:
        calls=[SimpleNamespace(id=c.get("id"),function=SimpleNamespace(**c["function"])) for c in calls]
    message=SimpleNamespace(content=msg.get("content"),tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)],usage=SimpleNamespace(**raw["usage"]))

def evaluate(category,question,truth,raw):
    if category not in {"irrelevance","simple_python","multiple"}: raise ValueError("unsupported category")
    result=handler.parse(api_object(raw))["model_responses"]
    if category=="irrelevance":
        return up._evaluate_single_relevance_entry(handler,question["id"],result,question,MODEL_LABEL,category)
    return up._evaluate_single_ast_entry(handler,question["id"],result,truth,question,MODEL_LABEL,
                                         category,up.Language.PYTHON,up.ReturnFormat.PYTHON)
