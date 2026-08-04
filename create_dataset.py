import pandas as pd
import random

positive_templates = [
    "This movie was amazing and enjoyable",
    "I really loved this movie",
    "The story was interesting and engaging",
    "The acting was excellent",
    "The visuals were beautiful",
    "The music was fantastic",
    "I enjoyed every moment of the movie",
    "The performances were outstanding",
    "The movie was entertaining and fun",
    "The story was emotional and powerful",
    "This is one of the best movies I have watched",
    "The direction was excellent",
    "The movie exceeded my expectations",
    "The characters were interesting and memorable",
    "I would definitely recommend this movie"
]

negative_templates = [
    "This movie was boring and disappointing",
    "I did not enjoy this movie",
    "The story was weak and confusing",
    "The acting was terrible",
    "The visuals were disappointing",
    "The music was annoying",
    "The movie was a complete waste of time",
    "The performances were poor",
    "The movie was slow and boring",
    "The story was predictable and weak",
    "This is one of the worst movies I have watched",
    "The direction was terrible",
    "The movie failed to meet my expectations",
    "The characters were boring and forgettable",
    "I would not recommend this movie"
]

intensifiers = [
    "",
    "really ",
    "very ",
    "extremely ",
    "surprisingly "
]

reviews = []

# Generate 100 positive reviews
for _ in range(100):
    text = random.choice(positive_templates)
    reviews.append([text, "positive"])

# Generate 100 negative reviews
for _ in range(100):
    text = random.choice(negative_templates)
    reviews.append([text, "negative"])

random.shuffle(reviews)

df = pd.DataFrame(reviews, columns=["review", "sentiment"])

df.to_csv("data/movie_reviews.csv", index=False)

print("Dataset created successfully!")
print("Total reviews:", len(df))
print(df["sentiment"].value_counts())
print(df.head())