import importlib.util
import unittest

HAS_GRADIO = importlib.util.find_spec("gradio") is not None


@unittest.skipUnless(HAS_GRADIO, "needs gradio (pip install -r requirements-windows.txt)")
class CheckAccuracyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import accuracy_page
        cls.page = accuracy_page

    def test_message_counts_and_highlighted_text(self):
        message, counts, tokens = self.page.check_accuracy(self.page.EXAMPLE_SAID, self.page.EXAMPLE_READ)
        self.assertIn("80% of the spoken words were read correctly", message)
        self.assertIn("40.0%", message)
        self.assertEqual(dict(counts)["Wrong words"], 1)
        self.assertIn(("find (said: fine) ", "wrong word"), tokens)

    def test_asks_for_both_texts(self):
        for said, read in (("", "hello"), ("hello", "  "), ("", "")):
            message, counts, tokens = self.page.check_accuracy(said, read)
            self.assertIn("Fill in both boxes", message)
            self.assertEqual((counts, tokens), ([], []))

    def test_punctuation_only_reference(self):
        message, counts, tokens = self.page.check_accuracy("...", "hello")
        self.assertIn("no words", message)
        self.assertEqual((counts, tokens), ([], []))

    def test_page_builds_inside_a_second_route(self):
        import gradio as gr
        with gr.Blocks() as app:
            gr.Markdown("first page")
        with app.route("Check accuracy", "/accuracy"):
            self.page.build_accuracy_page()
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
