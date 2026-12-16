"""Dump a tau2 domain's agent tool schemas for make_seed.py (tau2 venv). Usage: dump_tools_domain.py DOMAIN OUT.json"""
import importlib
import json
import sys

dom, out = sys.argv[1], sys.argv[2]
env = importlib.import_module(f"tau2.domains.{dom}.environment").get_environment()
tools = env.get_tools()
print("n agent tools", len(tools), [t.openai_schema["function"]["name"] for t in tools])
print("policy chars", len(env.get_policy()))
json.dump([t.openai_schema for t in tools], open(out, "w"), indent=1)
