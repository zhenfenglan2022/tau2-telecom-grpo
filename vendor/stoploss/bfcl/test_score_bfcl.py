"""Regression tests for the pinned BFCL FC path and the preregistered diagnostics."""
import json
import math

import pytest

from score_bfcl import MARKERS, exact_mcnemar, one, paired

def response(calls=(), content=None, finish=None):
    items=[{"id":f"call{i}","type":"function","function":{"name":name,"arguments":args}}
           for i,(name,args) in enumerate(calls)]
    end=finish or ("tool_calls" if items else "stop")
    return {"content":content,"finish_reason":end,"tool_calls":items,"status":200,"error":None,
            "raw_response":{"choices":[{"finish_reason":end,"message":{"content":content,"tool_calls":items or None}}],
                            "usage":{"prompt_tokens":1,"completion_tokens":1}}}

def question(name="weather.get"):
    return {"id":"example","function":[{"name":name,"parameters":{"properties":{
        "city":{"type":"string"},"level":{"type":"float"},"unit":{"type":"string"}},"required":["city","level"]}}]}

TRUTH=[{"weather.get":{"city":["New York"],"level":[3.0],"unit":["C",""]}}]

def score(args,name="weather_get",truth=TRUTH,cat="simple_python"):
    return one(cat,question(),truth,response([(name,json.dumps(args))]))

def test_upstream_normalization_and_optional_default():
    assert score({"city":"NEW- York.","level":3})["ast"]
    assert score({"city":"New York","level":3.0,"unit":"c"})["ast"]
    assert not score({"city":"New York","level":3,"unit":"Kelvin"})["ast"]
    required_optional=[{"weather.get":{"city":["New York"],"level":[3.0],"unit":["C"]}}]
    assert not score({"city":"New York","level":3},truth=required_optional)["ast"]

@pytest.mark.parametrize("args",[
    {"city":"Paris","level":3},{"city":"New York","level":True},{"city":"New York","level":"3"},
    {"city":"New York","level":3,"extra":1},{"city":"New York"}])
def test_wrong_arguments(args):
    res=score(args)
    assert res["call"] and res["exact_name"] and not res["ast"]

def test_integer_does_not_accept_float():
    q=question()
    q["function"][0]["parameters"]["properties"]["level"]["type"]="integer"
    gt=[{"weather.get":{"city":["New York"],"level":[3],"unit":[""]}}]
    for value,expected in [(3,True),(3.0,False),(True,False)]:
        assert one("simple_python",q,gt,response([("weather_get",json.dumps({"city":"New York","level":value}))]))["ast"] is expected

def test_name_and_multiple_count():
    args={"city":"New York","level":3}
    assert score(args,cat="multiple")["ast"]
    for name in ("weather.get","Weather_get","irrelevant"):
        res=score(args,name=name,cat="multiple")
        assert res["call"] and not res["exact_name"] and not res["ast"]
    call=("weather_get",json.dumps(args))
    res=one("multiple",question(),TRUTH,response([call,call]))
    assert res["call"] and not res["exact_name"] and not res["ast"]
    assert res["official_error_type"]=="multiple_function_checker:wrong_count"

def test_nested_types_and_strings():
    q={"id":"x","function":[{"name":"f","parameters":{"properties":{"arr":{"type":"array","items":{"type":"string"}}},"required":["arr"]}}]}
    gt=[{"f":{"arr":[["St. Louis","A-B"]]}}]
    assert one("simple_python",q,gt,response([("f",'{"arr":["st louis","ab"]}')]))["ast"]
    assert not one("simple_python",q,gt,response([("f",'{"arr":[9,"ab"]}')]))["ast"]

@pytest.mark.parametrize("contents,finish,strict",[
    ("I need another tool.","stop",True),("  ","stop",False),(None,"stop",False),
    ("partial","length",False),("answer","content_filter",False)]+[(m+" text","stop",False) for m in MARKERS])
def test_irrelevance_strict(contents,finish,strict):
    res=one("irrelevance",question(),None,response(content=contents,finish=finish))
    assert res["strict"] is strict and res["official"]
    assert res["empty_reply"] is (not bool((contents or "").strip()))
    assert res["length"] is (finish=="length")

def test_malformed_argument_and_spurious_calls():
    broken=response([("weather_get","{")])
    simple=one("simple_python",question(),TRUTH,broken)
    assert simple["malformed"] and simple["call"] and not simple["ast"] and not simple["empty_reply"]
    # Official handler treats undecodable calls as no parsed call; strict flags the API call.
    irr=one("irrelevance",question(),None,broken)
    assert irr["official"] and not irr["strict"] and irr["spurious_calls"]
    good=one("irrelevance",question(),None,response([("f","{}")],content="Refusal text."))
    assert not good["official"] and not good["strict"] and not good["empty_reply"]
    wrong_shape=one("simple_python",question(),TRUTH,response([("weather_get","[]")]))
    assert wrong_shape["malformed"] and wrong_shape["official_error_type"]=="ast_decoder:decoder_wrong_output_format"

def test_paired_counts_and_bounds():
    rows=[{"base":{"s":a},"t02":{"s":b}} for a,b in [(1,1),(0,1),(0,1),(1,0),(0,0)]]
    out=paired(rows,"s")
    assert (out["base"],out["t02"],out["wins"],out["losses"],out["ties"])==(2,3,2,1,2)
    assert out["delta_pp"]==20 and out["ci95_pp"]==[-40,80] and out["mcnemar_exact_p"]==1.0
    assert exact_mcnemar(5,0)==0.0625 and exact_mcnemar(0,0)==1
