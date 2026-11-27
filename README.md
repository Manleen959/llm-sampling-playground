# LLM next word demo

A small page that shows how temperature, top-k and top-p change which word a language model picks next.

I made it after finishing the course Generative AI with Large Language Models (DeepLearning.AI and AWS).

## Files

- `index.html` - the demo. Open it in a browser, nothing to install. The word scores are made up for the example, they are not from a real model.
- `summarize_dialogue_demo.py` - summarizes a short dialogue with FLAN-T5 using zero-shot, one-shot and few-shot prompts. Meant to run in Google Colab:

  ```
  pip install transformers sentencepiece torch
  python summarize_dialogue_demo.py
  ```

## Certificate

https://www.deeplearning.ai/certificates/c72d08b2-9d25-4913-b390-6e0abafe971a
