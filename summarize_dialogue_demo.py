# Summarize a short dialogue with FLAN-T5 using zero-shot, one-shot and few-shot prompts.
# Based on the dialogue summarization lab idea from the course.
# Install first: pip install transformers sentencepiece torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# worked examples used for one-shot and few-shot
examples = [
    ("#Person1#: Can we move the team meeting to Thursday?\n#Person2#: Sure, 3 pm works for me.",
     "Person1 asks to move the team meeting to Thursday and Person2 agrees to 3 pm."),
    ("#Person1#: My order arrived damaged.\n#Person2#: Sorry about that, I'll send a replacement today.",
     "Person1 says the order arrived damaged and Person2 will send a replacement today."),
]

# change this to try your own dialogue
dialogue = ("#Person1#: Did you finish the project report?\n"
            "#Person2#: Almost, I still need to add the charts.\n"
            "#Person1#: Great, please send it by Friday.\n"
            "#Person2#: Will do.")


def make_prompt(num_examples):
    prompt = ""
    for text, summary in examples[:num_examples]:
        prompt += "Dialogue:\n" + text + "\n\nWhat was going on?\n" + summary + "\n\n"
    prompt += "Dialogue:\n" + dialogue + "\n\nWhat was going on?\n"
    return prompt


def summarize(prompt, **settings):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    output = model.generate(input_ids, max_new_tokens=60, **settings)
    return tokenizer.decode(output[0], skip_special_tokens=True)


print("Zero-shot:", summarize(make_prompt(0)))
print("One-shot:", summarize(make_prompt(1)))
print("Few-shot:", summarize(make_prompt(2)))

print("\nFew-shot with sampling (temperature 0.7, top_p 0.9), run 3 times:")
for i in range(3):
    print("-", summarize(make_prompt(2), do_sample=True, temperature=0.7, top_p=0.9))
