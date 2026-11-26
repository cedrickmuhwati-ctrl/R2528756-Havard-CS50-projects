# Analysis

## Layer 1, Head 6

This head appears to pay attention to the [MASK] token. In the diagram, determiners ("the"), the final period, and the [CLS] and [SEP] tokens all attend most strongly to [MASK], which produces one bright column, while most content words such as "cat", "sat" and "window" do not. This may help the model gather information about the masked position early in the network.

Example Sentences:
- The cat sat on the [MASK] near the window.
- The dog slept on the [MASK] near the door.

## Layer X, Head Y

This head appears to pay attention to sentence-final punctuation. Almost every token attends most strongly to the period at the end of the sentence, which shows up as a single bright column on the "." token, regardless of the word's part of speech. The period may serve as a summary position for the whole sentence.

Example Sentences:
- The cat sat on the [MASK] near the window.
- The dog slept on the [MASK] near the door.