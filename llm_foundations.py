from transformers import pipeline, AutoTokenizer

# SECTION A.1 - Text Generation using DistilGPT-2
model = pipeline("text-generation", model="distilgpt2")

prompt = "AI is transforming industries by"

print("SECTION A.1 - Text Generation\n")
for i in range(3):
    output = model(prompt, max_length=40)[0]["generated_text"]
    print(f"Output {i+1}: {output}\n")

# SECTION A.2 - Tokenisation using Flan-T5 tokenizer
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")

sentence = "LLMs are powerful tools for natural language understanding."
tokens = tokenizer.tokenize(sentence)
token_ids = tokenizer.encode(sentence, add_special_tokens=False)

print("SECTION A.2 - Tokenisation\n")
print("Sentence:", sentence)
print("Tokens:", tokens)
print("Token IDs:", token_ids)
print("Sequence Length:", len(token_ids))
