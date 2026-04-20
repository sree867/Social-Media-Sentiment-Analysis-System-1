import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import re

# -----------------------------
# 1. Sample Dataset
# -----------------------------
data = {
    "text": [
        "I love the new update, it's amazing!",
        "Worst service ever, totally disappointed.",
        "The product is okay, nothing special.",
        "Great features, very happy with the performance.",
        "Too expensive for the quality offered.",
        "Fantastic customer support, quick response!",
        "Bad experience, will not recommend.",
        "Average product, neither good nor bad.",
        "Absolutely love this brand, highly recommend.",
        "Service was fine but could be better."
    ],
    "sentiment": [
        "Positive", "Negative", "Neutral", "Positive", "Negative",
        "Positive", "Negative", "Neutral", "Positive", "Neutral"
    ],
    "date": [
        "2026-04-12", "2026-04-12", "2026-04-13", "2026-04-13", "2026-04-14",
        "2026-04-14", "2026-04-15", "2026-04-15", "2026-04-16", "2026-04-16"
    ]
}

df = pd.DataFrame(data)

# -----------------------------
# 2. Preprocessing
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|@\S+|#\S+|[^a-z\s]", "", text)
    return text

df['clean_text'] = df['text'].apply(clean_text)

# -----------------------------
# 3. Visualization 1: Sentiment Distribution
# -----------------------------
df['sentiment'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['green','red','blue'])
plt.title("Sentiment Distribution")
plt.ylabel("")
plt.show()

# -----------------------------
# 4. Visualization 2: Top 10 Frequent Words
# -----------------------------
all_words = " ".join(df['clean_text']).split()
word_counts = Counter(all_words)
common_words = pd.DataFrame(word_counts.most_common(10), columns=['Word','Count'])

sns.barplot(x='Word', y='Count', data=common_words, palette="viridis")
plt.title("Top 10 Frequent Words")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# 5. Visualization 3: Word Cloud
# -----------------------------
text = " ".join(df['clean_text'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Positive Sentiment Word Cloud")
plt.show()

# -----------------------------
# 6. Visualization 4: Sentiment Trend Over Time
# -----------------------------
trend = df.groupby(['date', 'sentiment']).size().reset_index(name='count')
sns.lineplot(x='date', y='count', hue='sentiment', data=trend, marker='o')
plt.title("Sentiment Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Posts")
plt.show()
