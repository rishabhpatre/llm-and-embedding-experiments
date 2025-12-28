from transformers import pipeline

t5 = pipeline("text2text-generation", model="google/flan-t5-base")

# Summarisation
summ_prompt = (
    "You will be given a paragraph. Produce ONE SENTENCE summary of about 25-30 words.\n\n"
    "Text: Agentic AI refers to AI systems that can take actions on behalf of a user, not just generate text. "
    "Agents can plan steps, use tools, call APIs, retrieve information, and execute tasks autonomously.\n"
    "Summary:"
)

summary = t5(
    summ_prompt,
    max_new_tokens=70,
    num_beams=4,
    do_sample=False,
    no_repeat_ngram_size=3
)[0]["generated_text"]

# Q&A
qa_prompt = (
    "Answer briefly:\n"
    "Q: Who discovered penicillin? A: Alexander Fleming\n"
    "Q: Who was the first president of America? A:"
)
qa = t5(qa_prompt, max_new_tokens=20, do_sample=False)[0]["generated_text"]

# Poem
poem_prompt = "Write a short 4 line poem about a rainbow."
poem = t5(
    poem_prompt,
    max_new_tokens=70,
    do_sample=True,
    temperature=0.8,
    no_repeat_ngram_size=3
)[0]["generated_text"]

print("SECTION B - Prompt Engineering\n")
print("Summary:", summary, "\n")
print("Q&A:", qa, "\n")
print("Poem:\n", poem)
