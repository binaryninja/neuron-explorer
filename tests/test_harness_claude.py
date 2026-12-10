import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"explorer"))
from harness_claude import ClaudeCaptures


class ClaudeCaptureTests(unittest.TestCase):
    def test_control_condition_and_commit_are_pinned_before_launch(self):
        with TemporaryDirectory() as directory:
            workbench=Mock(root=Path(directory))
            workbench.get.return_value={"id":"a"*32,"profile":"claude_code"}
            runner=ClaudeCaptures(workbench)
            try:
                with patch.object(runner.pool,"submit"),patch("harness_claude.subprocess.check_output",return_value="b"*40+"\n") as resolve:
                    result=runner.submit({"session_id":"a"*32,"env_variant":"nested","source_revision":"HEAD~1","workspace_name":"held_out"})
                self.assertEqual(result["source_revision"],"b"*40)
                self.assertEqual(result["env_variant"],"nested")
                self.assertFalse(result["root_env"])
                self.assertEqual(result["workspace_name"],"held_out")
                self.assertEqual(resolve.call_args.args[0],['git','rev-parse','--verify','HEAD~1^{commit}'])
            finally:runner.close()

    def test_invalid_repository_conditions_are_rejected(self):
        with TemporaryDirectory() as directory:
            workbench=Mock(root=Path(directory))
            workbench.get.return_value={"id":"a"*32,"profile":"claude_code"}
            runner=ClaudeCaptures(workbench)
            try:
                for change in ({"env_variant":"other"},{"workspace_name":"../host"},{"source_revision":"--help"}):
                    with self.assertRaises(ValueError):runner.submit({"session_id":"a"*32,**change})
            finally:runner.close()


if __name__=="__main__":unittest.main()
