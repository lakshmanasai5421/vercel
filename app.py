import os
import joblib
import numpy as np
import pandas as pd
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModel
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import LabelEncoder
import nltk

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
os.environ["CUDA_VISIBLE_DEVICES"] = ""

MODEL_DIR = "model"

# ---------------- PREPROCESS ----------------

def preprocess_data(df):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    def clean_text(text):
        text = str(text).lower()
        tokens = word_tokenize(text)
        tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalnum() and t not in stop_words]
        return ' '.join(tokens)

    text_columns = df.select_dtypes(include='object').columns
    for col in text_columns:
        df[f'processed_{col}'] = df[col].apply(clean_text)

    processed_text_cols = [c for c in df.columns if c.startswith('processed_')]
    X_text = df[processed_text_cols].astype(str).agg(' '.join, axis=1)

    return X_text.tolist()

# ---------------- ELECTRA ----------------

tokenizer = AutoTokenizer.from_pretrained("google/electra-base-discriminator")
model = AutoModel.from_pretrained("google/electra-base-discriminator")
model.eval()

def electra_feature_extraction(texts, batch_size=8):
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            out = model(**enc)

        tok = out.last_hidden_state
        mask = enc['attention_mask']
        mask_exp = mask.unsqueeze(-1).expand(tok.size()).float()

        sum_emb = torch.sum(tok * mask_exp, dim=1)
        sum_mask = mask_exp.sum(dim=1)
        emb = sum_emb / sum_mask

        all_embeddings.append(emb.cpu().numpy())

    return np.vstack(all_embeddings)

# ---------------- LOAD MODELS ----------------

title_model_path = os.path.join(MODEL_DIR, "ELECTRA_word_embeddings_title_ETC_model.pkl")
rating_model_path = os.path.join(MODEL_DIR, "ELECTRA_word_embeddings_rating_ETC_model.pkl")

final_model = {
    "title_ETC": joblib.load(title_model_path),
    "rating_ETC": joblib.load(rating_model_path)
}

labels1 = [
    'Awesome', 'Bad quality', 'Best in the market!', 'Brilliant', 'Classy product',
    'Decent product', 'Delightful', 'Does the job', 'Excellent', 'Fabulous!', 'Fair', 'Good',
    'Good choice', 'Good quality product', 'Great product', 'Highly recommended', 'Just okay',
    'Just wow!', 'Mind-blowing purchase', 'Must buy!', 'Nice', 'Nice product', 'Perfect product!',
    'Pretty good', 'Really Nice', 'Simply awesome',
    "Simply awesome. Go for it. it's an iPhone after all.",
    'Super!', 'Terrific', 'Terrific purchase', 'Value-for-money', 'Very Good', 'Wonderful',
    'Worth every penny', 'Worth the money'
]

labels2 = [3.0, 4.0, 5.0]

le_title = LabelEncoder().fit(labels1)
le_rating = LabelEncoder().fit([str(x) for x in labels2])

label_encoders = {"title": le_title, "rating": le_rating}

# ---------------- PREDICT ----------------

def predict_csv(file):
    df = pd.read_csv(file.name)

    X = preprocess_data(df)
    feats = electra_feature_extraction(X)

    df_out = df.copy()

    for target in ['title', 'rating']:
        preds = final_model[f"{target}_ETC"].predict(feats)
        df_out[f"Predicted_{target}"] = label_encoders[target].inverse_transform(preds)

    out_path = "predicted_output.csv"
    df_out.to_csv(out_path, index=False)

    return out_path, df_out.head()

# ---------------- UI ----------------

with gr.Blocks() as demo:
    gr.Markdown("## ELECTRA Product Review Prediction")
    gr.Markdown("Upload CSV to predict Title and Rating")

    file_in = gr.File(label="Upload CSV File")
    btn = gr.Button("Predict")

    file_out = gr.File(label="Download Predictions")
    table = gr.Dataframe(label="Preview")

    btn.click(fn=predict_csv, inputs=file_in, outputs=[file_out, table])

demo.launch()
