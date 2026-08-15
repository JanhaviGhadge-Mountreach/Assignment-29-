
SESSION 29 - EMOTION CLASSIFICATION

Best Model:
Bag of Words

Best Accuracy:
0.7466

FILES:

1. app.py
   Streamlit frontend.

2. best_emotion_model.pkl
   Trained Multinomial Naive Bayes model.

3. best_emotion_vectorizer.pkl
   Best text vectorizer.

4. vectorizer_comparison.csv
   Comparison of BoW, Bigrams and TF-IDF.

5. cleaned_emotions.csv
   Cleaned emotion dataset.

6. requirements.txt
   Required Python libraries.


HOW TO RUN:

Open this folder in VS Code.

Open PowerShell in the folder.

Install libraries:

pip install -r requirements.txt

Then run:

streamlit run app.py


The Streamlit application will open in your browser.
