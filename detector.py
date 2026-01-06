import pandas as pd
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 1. LOAD DATA 
# (Using the path verified in your previous steps)
try:
    true_df = pd.read_csv('data/data/True.csv')
    fake_df = pd.read_csv('data/data/Fake.csv')
    print("✅ Files loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Check if your files are in data/data/")
    exit()

# 2. PREPROCESSING
# Add labels to distinguish between real and fake
true_df['label'] = 'REAL'
fake_df['label'] = 'FAKE'

# Combine the datasets and shuffle them randomly
df = pd.concat([true_df, fake_df]).sample(frac=1).reset_index(drop=True)

# 3. SPLIT DATA
# x = news text, y = the label (REAL/FAKE)
# 80% used for training, 20% reserved for testing
x_train, x_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=7)

# 4. VECTORIZATION (Turning text into numbers)
# We use TF-IDF to find important words and ignore common "stop words" like 'the', 'is', 'a'
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
tfidf_train = tfidf_vectorizer.fit_transform(x_train) 
tfidf_test = tfidf_vectorizer.transform(x_test)

# 5. MODEL TRAINING
# Passive Aggressive Classifier is ideal for large text datasets
pac = PassiveAggressiveClassifier(max_iter=50)
pac.fit(tfidf_train, y_train)

# 6. EVALUATION
y_pred = pac.predict(tfidf_test)
score = accuracy_score(y_test, y_pred)
print(f'✨ Model Accuracy: {round(score*100,2)}%')

# 7. VISUALIZATION
# This generates a chart showing how many were correctly vs. incorrectly predicted
cm = confusion_matrix(y_test, y_pred, labels=['FAKE', 'REAL'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['FAKE', 'REAL'])
disp.plot(cmap=plt.cm.Blues)
plt.title("Fake vs True News Confusion Matrix")
print("📊 Closing the graph window will continue the script...")
plt.show()

# 8. SAVE THE MODEL
# This saves the 'brain' so you can use it later without retraining
pickle.dump(pac, open('news_model.pkl', 'wb'))
pickle.dump(tfidf_vectorizer, open('tfidf_vectorizer.pkl', 'wb'))
print("💾 Model saved as 'news_model.pkl'")

# 9. MANUAL TESTING FUNCTION
def check_news(text):
    data = tfidf_vectorizer.transform([text])
    prediction = pac.predict(data)
    print(f"\n--- MANUAL TEST RESULT ---")
    print(f"PREDICTION: This news is {prediction[0]}")

# Example Test
check_news("The government has announced a new law regarding electric vehicles today.")