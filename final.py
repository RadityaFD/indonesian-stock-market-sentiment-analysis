import streamlit as st
import pickle
import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import random
import base64
import os


st.set_page_config(page_title="session_update_fix", layout="wide")


# GUIDE
GUIDE = 0
if GUIDE:
    st.markdown("""
        <style>
            .guide-center-vertical{
                position: fixed;
                top: 0;
                left: 50%;
                width: 1px;
                height: 100vh;
                background-color: rgba(255, 0, 0, 0.4);
                z-index: 9999;
            }
            
            .guide-center-horizontal{
                position: fixed;
                left: 0;
                top: 50%;
                height: 1px;
                width: 100vw;
                background-color: rgba(0, 255, 0, 0.4);
                z-index: 9999;
            }
        </style>
        <div class="guide-center-vertical"></div>
        <div class="guide-center-horizontal"></div>
    """, unsafe_allow_html=True)


@st.cache_data
def get_base64(bg):
    with open(bg, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

bg = get_base64("10-dark-blue-bg.jpg")

#   REMOVE STREAMLIT PADDING
st.markdown(
    """
    <style>
        .main > div:first-child{
            padding-top: 0rem !important;
        }

        .block-container{
            padding-top: 0 !important;
        }      
    </style>
    """, unsafe_allow_html=True
)

#   BANNER
st.markdown(
   f"""
    <style>
        .full-width-banner {{
            background-image: url("data:image/jpeg;base64, {bg}");
            background-size: cover;
            background-position: center;

            width: 100vw;
            margin-left: calc(50% - 50vw);
            margin-right: calc(50% - 50vw);
            margin-top: 10px;
            margin-bottom: 50px;
            color: white;
            text-align: left;

            display: flex;
            flex-direction: column;
            justify-content: space-between;
            padding: 40px;
            position: relative;
            height: 440px;
        }}

        .full-width-banner::before {{
            content: "";
            position: absolute;
            inset: 0;
            z-index: 1;
        }}

        .banner-content{{
            margin-top: 40px;
            margin-bottom: auto;
            text-align: left;
        }}

        .banner-title {{
            font-size: 80px !important;
            margin-top: auto !important;
            margin-bottom: 30px !important;
        }}

        .banner-author {{
            font-size: 14px !important;
            font-weight: 500 !important;
            text-align: center;
            margin-top: 60px !important;
        }}
 
        .navbar {{
            position: relative !important;
            z-index: 3 !important;
            justify-content: center !important;
            display: flex !important;
            align-items: center !important;
            margin-top: 5px;
        }}

        .navbar a {{
            width: 170px;
            color: white;
            text-decoration: none;
            font-size: 16px;
            font-weight: 500 !important;
            cursor: pointer;
            text-align: center;
        }}

        .navbar a:hover {{
            color: #1f8ff7
        }}

        .section-container {{
            max-width: 900px;
            height: 100px;
            margin: auto;
            padding: 30px 20px;
            outline: 2px solid red;
        }}

        .card {{
            background-color: #1e1e1e;
            padding: 25px;
            border-radius: 12px;
            border: 1px solid #444;
            margin-bottom: 25px;
        }}

        .section-title {{
            font-size: 28px;
            font-weight: 600;
        }}

        .result-container {{
            max-width: 1000px;
            margin: auto;
            margin-top: 40px;
            outline: 2px solid blue;
        }}
    </style>
    <div class="full-width-banner">
        <div class="navbar">
            <a href="#cara-menggunakan-website-ini">Cara Menggunakan</a>
            <a href="#tentang-kami">Tentang Kami</a>
        </div>
        <div class="banner-content">
            <h1 class="banner-title">Analisis Sentimen Tweet X Mengenai Pasar Saham di Indonesia</h1>
            <h3 class="banner-author">Raditya Fauzan Dwiantono - 2301861516</h3>
        </div>
    </div>
    """,unsafe_allow_html=True
)

st.markdown("""
    <style>
        .result-container .block-container{
            padding-top: 0 !important;
            margin-top: 0 !important;
        }
            
        .result-container [data-testid="column"]{
            margin-top: 0 !important;
        }
            
        .result-container .plotly{
            margin-top: 15px !important;
        }
    </style>
""", unsafe_allow_html=True)

# MULAI BUTTON COLOR
st.markdown("""
<style>
    button[kind="primary"]{
        background-color: green !important;
        color: white !important;
        border: none !important;
    }
        
    button[kind="primary"]:hover{
        background-color: darkgreen !important;
    }
</style>
""", unsafe_allow_html=True)

model = pickle.load(open("tfidf_svc.sav", "rb"))
data = pd.read_csv("IDSMSA.csv")

if "tweet_input" not in st.session_state:
    st.session_state.tweet_input = ""

if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False

if "pred_result" not in st.session_state:
    st.session_state.pred_result = None

if "proba_pred" not in st.session_state:
    st.session_state.proba_pred = None

kamus_alay = pd.read_csv("kamusalay.csv", encoding='ISO-8859-1', header=None)
kamus_alay_dict = kamus_alay.set_index(0).to_dict('dict')[1]
kamus_alay_dict.pop('ihsg', None)

stop_words = set(stopwords.words('indonesian'))

def clean_text(text):

    text = text.replace('[URL]', '')
    text = text.replace('[HASHTAG]', '')
    text = text.replace('[MENTION]', '')
    text = text.replace('[USERNAME]', '')

    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+|#', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)

    text = word_tokenize(text)

    word_dict = []

    for word in text:
        word_dict.append(kamus_alay_dict.get(word, word))
    text = " ".join(word_dict)

    more_stopword = ["sih", "nya", "tagar"]
    stopword_user = StopWordRemoverFactory().get_stop_words() + more_stopword
    token_new = word_tokenize(text)
    filter_new = []
    filter_new2 = [word.strip() for word in token_new]
    filter_new = [word for word in filter_new2 if not word in stopword_user]
    text = " ".join(filter_new) 

    return text

st.markdown('<h2 class="section-title">Masukan Tweet untuk Mengetahui Sentimen</h2>', unsafe_allow_html=True)

tweet_input = st.text_area("", value=st.session_state.tweet_input, key="tweet_textarea", placeholder="Masukan Tweet disini")

def set_random_tweet():
    random_tweet = random.choice(data["Sentence"].dropna().to_list())
    st.session_state.tweet_input = random_tweet
    st.session_state.tweet_textarea = random_tweet


    
col_empty, col_random, col_button = st.columns([8, 1.8, 0.6], border=False)


with col_empty:
    st.empty()

with col_random:

    st.button("Gunakan Tweet Random", on_click=set_random_tweet)
      
     
with col_button:
    pred_btn = st.button("Mulai", type="primary")


if pred_btn:
    if tweet_input.strip() == "":
        st.warning("Masukan tweet terlebih dahulu!")
    else:
        cleaned = clean_text(st.session_state.tweet_textarea)

        pred = model.predict([cleaned])[0]
        proba = model.predict_proba([cleaned])[0]

        st.session_state.prediction_done = True
        st.session_state.pred_result = pred
        st.session_state.proba_pred = proba
        st.session_state.cleaned_tweet = cleaned
        st.session_state.random = False

st.markdown('<div style="outline: 0px solid red; height: 80px"></div>', unsafe_allow_html=True)
    
if st.session_state.get("prediction_done"):

    cleaned = st.session_state.cleaned_tweet
    pred = st.session_state.pred_result
    proba = st.session_state.proba_pred

   

    col1, col0, col2 = st.columns([1, 0.1, 1], vertical_alignment="center", border=False)

    with col1:

        st.markdown('<div style="height: 0px; outline: 0px solid red;"></div>', unsafe_allow_html=True)

        st.markdown(
        f"""
        <div style="
            background-color: #2b2b2b;
            padding: 15px 20px;
            border-radius: 12px;
            border: 1px solid #444;
            margin-top: 15px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        ">
            <b style="color:#f5f5f5;">Tweet setelah preprocessing:</b><br>
            <span style="color:#ddd;">{cleaned}</span>
        </div>
        """,
        unsafe_allow_html=True
        )
        
        labels = ["Positive", "Negative", "Neutral"]

        if pred == 0:
            sentiment_text = "Sentimen Positif"
            sentiment_color = "#4CAF50"
        elif pred == 1:
            sentiment_text = "Sentimen Negatif"
            sentiment_color = "#E53935"
        else:
            sentiment_text = "Sentimen Netral"
            sentiment_color = "#2196F3"

        st.markdown(
            f"""
                <div style="
                    background-color: {sentiment_color};
                    text-align: center;
                    color: white;
                    padding: 15px 20px;
                    border-radius: 10px;
                    font-size: 18px;
                    font-weight: bold;
                    margin-top: 20px;
                    margin-bottom: 20px;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
                ">
                {sentiment_text}
                </div>
            """, unsafe_allow_html=True
        )

    chart = pd.DataFrame({
        "Sentimen":labels,
        "Probabilitas": proba*100
    })


    fig = px.bar(
        chart,
        x = "Sentimen",
        y = "Probabilitas",
        text = chart["Probabilitas"].map(lambda x: f"{x:.1f}%"),
        color = "Sentimen",
        color_discrete_map = {"Positive": "#4CAF50", "Negative": "#E53935", "Neutral": "#2196F3"},
        title = "Persentase Sentimen"
    )

    fig.update_traces(
        textposition = "outside",
        textfont_size = 12,
        cliponaxis = False
    )

    fig.update_layout(
        yaxis = dict(title="Persentase", range=[0,105]),
        xaxis_title = "",
        title_font_size = 16,
        title_x = 0.4,
        height = 400,
        width = 300,
        showlegend = False
    )

    with col2:
        st.plotly_chart(fig, use_container_width=True)

st.markdown('<div style="outline: 0px solid red; height: 80px;"></div>', unsafe_allow_html=True)

col_howto, col_gap, col_about = st.columns([1, 0.3, 1], vertical_alignment="top", border=False)
with col_howto:

    st.markdown("<h2>Cara Menggunakan Website ini</h2>", unsafe_allow_html=True)
    st.markdown("""
    1. Masukan Tweet pada kolom input, atau klik tombol **"Gunakan Tweet Random"** untuk menggunakan contoh Tweet.
    2. Klik tombol **"Predict"** untuk melakukan prediksi sentimen.
    3. Hasil tweet setelah preprocessing, hasil sentimen, beserta dengan grafik probabilitas sentimen dapat dilihat dibawahnya
    """)

with col_about:
    st.markdown("<h2>Tentang Kami</h2>", unsafe_allow_html=True)
    st.markdown("""
    Aplikasi berbasis web ini dibuat untuk keperluan tugas akhir di Universitas Bina Nusantara pada program studi School of Computer Science dengan jusrusan Computer Science oleh Raditya Fauzan Dwiantono dengan nomor NIM 2301861516
    """)

