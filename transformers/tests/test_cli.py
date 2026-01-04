import unittest
from unittest.mock import patch

from transformers.testing_utils import CaptureStd

class CLITest(unittest.TestCase):
    @patch("sys.argv", ["fakeprogrampath", "env"])
    def test_cli_env(self):
        
        import transformers.commands.transformers_cli

        with CaptureStd() as cs:
            transformers.commands.transformers_cli.main()
        assert "Python version" in cs.out
        assert "Platform" in cs.out
        assert "Using distributed or parallel set-up in script?" in cs.out
