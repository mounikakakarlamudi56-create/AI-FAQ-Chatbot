import nltk
from faq_data import faqs
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download tokenizer (only first time)
nltk.download('punkt', quiet=True)

questions = list(faqs.keys())
answers = list(faqs.values())

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

print("=" * 55)
print("          AI FAQ CHATBOT")
print("=" * 55)
print("Type your question below.")
print("Type 'exit' to quit.")
print("=" * 55)

while True:

    user_question = input("\nYou: ")

    if user_question.lower() == "exit":
        print("\nBot: Thank you for chatting. Have a wonderful day!")
        break

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vector, question_vectors)

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score > 0.30:
        print("\nBot:", answers[best_match])
    else:
        print("\nBot: Sorry, I couldn't find a suitable answer for your question.")