import json, sys
from tau2.domains.banking_knowledge.environment import get_environment
from tau2.agent.llm_agent import SYSTEM_PROMPT, AGENT_INSTRUCTION
env = get_environment(retrieval_variant="bm25")
tools = env.get_tools()
print("n agent tools", len(tools))
for t in tools:
    s = t.openai_schema["function"]
    print(" -", s["name"], "| params:", list(s.get("parameters", {}).get("properties", {}).keys()), "|", (s.get("description") or "")[:90].replace("\n", " "))
ut = env.get_user_tools() if hasattr(env, "get_user_tools") else []
print("n user tools", len(ut or []))
pol = env.get_policy()
print("policy chars", len(pol))
sp = SYSTEM_PROMPT.format(domain_policy=pol, agent_instruction=AGENT_INSTRUCTION)
print("system prompt chars", len(sp))
print(sp[:600])
print("...")
print(sp[-1500:])
json.dump([t.openai_schema for t in tools], open(sys.argv[1], "w"), indent=1)
