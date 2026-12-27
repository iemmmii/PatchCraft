from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from patchcraft import (
    CommandPolicyGuard,
    LocalWorkspaceEnvironment,
    PatchCraftAgent,
    PolicyConfig,
    PolicyVerdict,
    StructuredFileEditor,
)


def test_policy_guard_v2_blocks_quote_evasion_imds_and_script_secret_exfiltration() -> None:
    guard = CommandPolicyGuard(PolicyConfig(deny_patterns=[r"rm\s+-rf\s+/"]))

    # 1. Quote-split obfuscation (`r'm' -rf /`) -> DENIED!
    assert guard.evaluate("r'm' -rf /").verdict == PolicyVerdict.DENY
    assert guard.evaluate('c"a"t .env').verdict == PolicyVerdict.DENY

    # 2. Encoded/copied secret reads, env interpolation, and Python/Node script exfiltration -> DENIED!
    assert guard.evaluate("base64 .env").verdict == PolicyVerdict.DENY
    assert guard.evaluate("echo $DEEPSEEK_API_KEY").verdict == PolicyVerdict.DENY
    assert guard.evaluate('python3 -c "print(open(\'.env\').read())"').verdict == PolicyVerdict.DENY
    assert guard.evaluate("node -e 'console.log(process.env.AWS_SECRET_ACCESS_KEY)'").verdict == PolicyVerdict.DENY

    # 3. Cloud IMDS credential metadata SSRF -> DENIED!
    assert guard.evaluate("curl -s http://169.254.169.254/latest/meta-data/iam/security-credentials/").verdict == PolicyVerdict.DENY
    assert guard.evaluate("curl -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/").verdict == PolicyVerdict.DENY

    # 4. Normal engineering commands remain ALLOWED!
    assert guard.evaluate("python -m pytest -q tests/test_locks.py").verdict == PolicyVerdict.ALLOW
    assert guard.evaluate("mvn -pl craft-orchestrator test").verdict == PolicyVerdict.ALLOW
    assert guard.evaluate("git diff --stat").verdict == PolicyVerdict.ALLOW


def test_structured_editor_apply_unified_diff_multifile_newfile_escape_and_rollback(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (tmp_path / "Order.java").write_text("public class Order {\n    int qty = 0;\n}\n", encoding="utf-8")

    editor = StructuredFileEditor(tmp_path)

    # 1. Valid multi-file unified diff + new file creation
    good_diff = """\
diff --git a/calc.py b/calc.py
--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(a: int, b: int) -> int:
-    return a - b
+    return a + b
diff --git a/helpers/new_util.py b/helpers/new_util.py
--- /dev/null
+++ b/helpers/new_util.py
@@ -0,0 +1,2 @@
+def double(x: int) -> int:
+    return x * 2
"""
    res = editor.apply_unified_diff(good_diff)
    assert res.ok is True
    assert res.rolled_back is False
    assert set(res.applied_files) == {"calc.py", "helpers/new_util.py"}
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")
    assert "return x * 2" in (tmp_path / "helpers" / "new_util.py").read_text(encoding="utf-8")

    # 2. Broken Java syntax in 2nd file rolls back BOTH files atomically!
    orig_calc = (tmp_path / "calc.py").read_text(encoding="utf-8")
    orig_java = (tmp_path / "Order.java").read_text(encoding="utf-8")
    bad_syntax_diff = """\
--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(a: int, b: int) -> int:
-    return a + b
+    return a + b + 1
--- a/Order.java
+++ b/Order.java
@@ -1,3 +1,3 @@
 public class Order {
-    int qty = 0;
+    int qty = ;;;
 }
"""
    rb = editor.apply_unified_diff(bad_syntax_diff, fail_on_syntax_error=True)
    assert rb.ok is False
    assert rb.rolled_back is True
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == orig_calc
    assert (tmp_path / "Order.java").read_text(encoding="utf-8") == orig_java

    # 3. Path traversal in diff header strictly blocked!
    escape_diff = "--- /dev/null\n+++ b/../../outside.py\n@@ -0,0 +1 @@\n+x = 1\n"
    with pytest.raises(PermissionError):
        editor.apply_unified_diff(escape_diff)


def test_patchcraft_agent_dispatches_native_apply_patch_with_auto_snapshot(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    class _DummyModel:
        def query(self, messages):  # pragma: no cover
            raise NotImplementedError

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    agent = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        step_limit=5,
        system_template="sys",
        instance_template="{{task}}",
    )
    diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 42\n"
    out = agent.execute_actions(
        {"extra": {"actions": [{"tool_name": "apply_patch", "arguments": json.dumps({"diff": diff})}]}}
    )
    assert out[0]["returncode"] == 0
    assert "auto_pre_batch_1" in out[0]["output"]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 42\n"
