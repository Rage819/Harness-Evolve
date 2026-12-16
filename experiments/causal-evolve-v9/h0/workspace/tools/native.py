from tau3_rpc import invoke


def execute_code(code: str = "", **kwargs):
    """Forward one code execution to the task's AppWorld world; returns AppWorld's output string."""
    return invoke("execute_code", {"code": code})
