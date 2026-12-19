"""Second page of the web interface: check how many words the lip reader got right.

The person types what was really said and pastes the lip reader's text. The comparison itself is in
wer.py. This file only builds the page, so it needs gradio but not the model.
"""
import gradio as gr

from wer import LABELS, WRONG, MISSED, EXTRA, compare, diff_tokens

EXAMPLE_SAID = "The weather is nice today and the traffic looks fine."
EXAMPLE_READ = "THE WEATHER IS NICE TODAY THE TRAFFIC LOOKS FIND AT ALL"

HOW_TO_READ = """\
**Word error rate (WER)** is the number of mistakes divided by the number of words that were really said.
A mistake is a *wrong word*, a *missed word* or an *extra word*. 0% means a perfect copy. It can go above
100% when the lip reader writes many extra words.

**Read correctly** is the share of the spoken words that appear in the right place. It ignores extra words.

How the texts are compared:

- Capital letters and punctuation are ignored, because the lip reader writes in capitals only.
- A part of the video that could not be read (`[part 2 could not be read]`) is left out, so its words
  count as missed.
- The comparison finds the alignment with the fewest mistakes, so one missed word does not turn every
  word after it into a mistake.

For scale: the best model in this project has a WER of 20.3% on the LRS3 test set, which has clear
close-up faces. Videos with poor light, a side view or fast speech usually do worse. Many sounds also look
the same on the lips (for example "pat", "bat" and "mat"), so some mistakes cannot be avoided.
"""


def check_accuracy(said, read):
    """Compare the two texts. Returns what the three result boxes show: message, counts, highlighted text."""
    if not said.strip() or not read.strip():
        return "**Fill in both boxes first.**", [], []
    try:
        result = compare(said, read)
    except ValueError as e:
        return f"**{e}**", [], []
    message = (f"**{result.accuracy:.0%} of the spoken words were read correctly.** "
               f"Word error rate: {result.wer:.1%} (lower is better).")
    return message, result.table(), diff_tokens(result.ops)


def build_accuracy_page():
    """Add the page's components. Call it inside `with app.route(...)`."""
    gr.Markdown("# Check accuracy\nCompare the lip reader's text with what was really said, word by word.")
    with gr.Row():
        said = gr.Textbox(label="What was really said", lines=8, placeholder="Type or paste the correct text")
        read = gr.Textbox(label="What the lip reader wrote", lines=8,
                          placeholder="Paste the text from the Lip Readers page, or from a *_transcript.txt file")
    check = gr.Button("Check accuracy", variant="primary", size="lg")
    gr.Examples([[EXAMPLE_SAID, EXAMPLE_READ]], inputs=[said, read], label="Try an example")

    message = gr.Markdown()
    with gr.Row():
        counts = gr.Dataframe(headers=["", "Words"], label="Counts", interactive=False, scale=1)
        diff = gr.HighlightedText(label="Word by word", combine_adjacent=False, show_legend=True, scale=2,
                                  color_map={LABELS[WRONG]: "orange", LABELS[MISSED]: "red",
                                             LABELS[EXTRA]: "blue"})
    with gr.Accordion("What do these numbers mean?", open=False):
        gr.Markdown(HOW_TO_READ)

    check.click(check_accuracy, [said, read], [message, counts, diff])
