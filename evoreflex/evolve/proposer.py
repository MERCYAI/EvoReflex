"""Expose the read-only skill interface to the patch proposer."""
import ast
import pathlib


def implementation_context() -> dict:
    harness = pathlib.Path(__file__).resolve().parents[1] / "harness"
    source = (harness / "code_agent.py").read_text(encoding="utf-8")
    defaults, sections = {}, []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == "SKILL_DEFAULTS" for n in node.targets):
            defaults = ast.literal_eval(node.value)
            sections.append(ast.get_source_segment(source, node))
        if isinstance(node, ast.ClassDef) and node.name == "CodeSession":
            sections.append(ast.get_source_segment(source, node))
    return {"skill_defaults": defaults, "read_only_executor_source": "\n\n".join(sections),
            "read_only_skill_api_and_restrictions": (harness / "skill_sandbox.py").read_text(encoding="utf-8"),
            "note": "Source is reference only. You may edit only the declared YAML route fields."}
