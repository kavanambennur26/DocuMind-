
import unittest
from unittest.mock import patch

from src.generation.rag_pipeline import RAGPipeline


class TestConversationMemory(unittest.TestCase):

    def setUp(self):
        # Create pipeline without running its full initialization.
        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline._conversations = {}
        self.pipeline.history = []

    def test_follow_up_detection(self):
        self.assertTrue(
            self.pipeline._is_follow_up("What about the second one?")
        )

    def test_independent_conversations(self):
        self.pipeline._remember(
            "conversation_a",
            "Question A",
            "Answer A",
            True,
        )
        self.pipeline._remember(
            "conversation_b",
            "Question B",
            "Answer B",
            True,
        )

        history_a = self.pipeline.get_history("conversation_a")
        history_b = self.pipeline.get_history("conversation_b")

        self.assertEqual(history_a[0]["answer"], "Answer A")
        self.assertEqual(history_b[0]["answer"], "Answer B")

    def test_history_limit(self):
        with patch(
            "src.generation.rag_pipeline.MAX_CONVERSATION_TURNS", 3
        ):
            for number in range(5):
                self.pipeline._remember(
                    "test",
                    f"Question {number}",
                    f"Answer {number}",
                    True,
                )

        history = self.pipeline.get_history("test")

        self.assertEqual(len(history), 3)
        self.assertEqual(history[0]["question"], "Question 2")

    def test_clear_history(self):
        self.pipeline._remember(
            "test",
            "Question",
            "Answer",
            True,
        )

        self.pipeline.clear_history("test")

        self.assertEqual(self.pipeline.get_history("test"), [])

    def test_unsupported_answer_not_used_as_anchor(self):
        self.pipeline._remember(
            "test",
            "Supported question",
            "Supported answer",
            True,
        )
        self.pipeline._remember(
            "test",
            "Unsupported question",
            "Unsupported answer",
            False,
        )

        anchor = self.pipeline._get_follow_up_anchor("test")

        self.assertEqual(anchor["answer"], "Supported answer")


if __name__ == "__main__":
    unittest.main()
