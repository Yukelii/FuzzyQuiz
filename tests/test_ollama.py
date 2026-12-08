import os
import unittest

from ollama import list as list_models

from ai_generator import MODEL


@unittest.skipUnless(
    __name__ == "__main__" or os.getenv("FUZZYQUIZ_LIVE_TESTS") == "1",
    "Requires a running Ollama model",
)
class OllamaTests(unittest.TestCase):
    def test_configured_model_is_available(self):
        self.assertIn(MODEL, [entry.model for entry in list_models().models])


if __name__ == "__main__":
    unittest.main()
