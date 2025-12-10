import os
import joblib
import numpy as np
import pandas as pd
import pymysql
import torch
from transformers import AutoTokenizer, AutoModel
from flask import Flask, render_template, request, redirect, url_for, flash
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import LabelEncoder
import nltk

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

app = Flask(__name__)
app.secret_key = "key"

MODEL_DIR = "model"
DATASET_DIR = "Dataset"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)


def preprocess_data(df, save_path=None, target_cols=None):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    def clean_text(text):
        text = str(text).lower()
        tokens = word_tokenize(text)
        tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalnum() and t not in stop_words]
        return ' '.join(tokens)

    if target_cols:
        df = df.drop(columns=[col for col in target_cols if col in df.columns], errors='ignore')

    text_columns = df.select_dtypes(include='object').columns

    for col in text_columns:
        df[f'processed_{col}'] = df[col].apply(clean_text)

    processed_text_cols = [col for col in df.columns if col.startswith('processed_')]
    X_text = df[processed_text_cols].astype(str).agg(' '.join, axis=1)

    if save_path:
        df.to_csv(save_path, index=False)

    return X_text.tolist(), {}


def electra_feature_extraction(texts, model_name='google/electra-base-discriminator', batch_size=16):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        encoded_input = tokenizer(batch_texts, padding=True, truncation=True, return_tensors='pt')

        with torch.no_grad():
            model_output = model(**encoded_input)

        token_embeddings = model_output.last_hidden_state
        attention_mask = encoded_input['attention_mask']
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = input_mask_expanded.sum(dim=1)

        embeddings = sum_embeddings / sum_mask
        all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


title_model_path = os.path.join(MODEL_DIR, "ELECTRA_word_embeddings_title_ETC_model.pkl")
rating_model_path = os.path.join(MODEL_DIR, "ELECTRA_word_embeddings_rating_ETC_model.pkl")

if os.path.exists(title_model_path) and os.path.exists(rating_model_path):
    final_model = {
        "title_ETC": joblib.load(title_model_path),
        "rating_ETC": joblib.load(rating_model_path)
    }
else:
    raise FileNotFoundError("Model files not found in model folder.")


labels1 = [
    'Awesome', 'Bad quality', 'Best in the market!', 'Brilliant', 'Classy product',
    'Decent product', 'Delightful', 'Does the job', 'Excellent', 'Fabulous!', 'Fair', 'Good',
    'Good choice', 'Good quality product', 'Great product', 'Highly recommended', 'Just okay',
    'Just wow!', 'Mind-blowing purchase', 'Must buy!', 'Nice', 'Nice product', 'Perfect product!',
    'Pretty good', 'Really Nice', 'Simply awesome', "Simply awesome. Go for it. it's an iPhone after all.",
    'Super!', 'Terrific', 'Terrific purchase', 'Value-for-money', 'Very Good', 'Wonderful',
    'Worth every penny', 'Worth the money'
]

labels2 = [3.0, 4.0, 5.0]

le_title = LabelEncoder()
le_title.fit(labels1)

le_rating = LabelEncoder()
le_rating.fit([str(x) for x in labels2])

label_encoders_original = {
    'title': le_title,
    'rating': le_rating
}


@app.route("/", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        file = request.files.get("file")

        if not file or not file.filename.endswith(".csv"):
            flash("Please upload a valid CSV file.", "danger")
            return redirect(url_for("predict"))

        test_path = os.path.join(DATASET_DIR, "uploaded_test.csv")
        file.save(test_path)

        df_test1 = pd.read_csv(test_path)
        X_text, _ = preprocess_data(df_test1, target_cols=["title", "rating"])
        features_test = electra_feature_extraction(X_text)

        df_result = df_test1.copy()

        for target in ['title', 'rating']:
            model_key = f"{target}_ETC"
            y_pred = final_model[model_key].predict(features_test)

            le = label_encoders_original[target]
            mapped_labels = le.inverse_transform(y_pred)

            df_result[f"Predicted_{target}"] = mapped_labels

        output_save_path = os.path.join(DATASET_DIR, "predicted_output.csv")
        df_result.to_csv(output_save_path, index=False)

        tables = [
            df_result.to_html(
                classes='table table-bordered table-striped table-hover',
                index=False
            )
        ]

        return render_template("predict.html", tables=tables)

    return render_template("predict.html", tables=None)


if __name__ == "__main__":
    app.run(debug=True)
