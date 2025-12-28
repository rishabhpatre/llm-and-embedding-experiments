from transformers import pipeline

sentiment = pipeline("sentiment-analysis")

texts = [
    "The hotel stay was amazing and the staff was very helpful.",
    "The flight was delayed for hours and the service was disappointing.",
    "The booking experience was okay, nothing special."
]

print("SECTION D - Sentiment Analysis\n")
for text in texts:
    result = sentiment(text)[0]
    print(text)
    print("Sentiment:", result["label"], "Score:", round(result["score"], 3))
    print()
