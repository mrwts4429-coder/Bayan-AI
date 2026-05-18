import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer


try:
    nltk.download('stopwords', quiet=True)
except Exception:
    pass
arabic_stopwords = set(stopwords.words('arabic'))

news_stopwords = {
    "قال", "ذكرت", "ذكر", "أكد", "أعلنت", "اعلن",
    "أوضح", "اوضح", "أشار", "اشار",
    "أضاف", "اضاف", "تابع", "لفت",
    "أفاد", "افاد", "صرح", "نقل",
    "خلال", "بعد", "قبل", "اليوم", "امس"
}
arabic_stopwords.update(news_stopwords)


def fix_tokenization(text):
    if not isinstance(text, str):
        return ""
    
    text = re.sub(r'([^\u0600-\u06FF\s])', r' \1 ', text)
    
    text = re.sub(r'([ا-ي])([A-Z])', r'\1 \2', text)
    
    return re.sub(r'\s+', ' ', text).strip()


def remove_stopwords(text):
    return " ".join([
        word for word in text.split()
        if word not in arabic_stopwords
    ])


def clean_text_final(text):
    text = fix_tokenization(text)
    
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ة", "ه", text)
    text = re.sub(r'[ًٌٍَُِّْ]', '', text)
    text = re.sub(r'[^\u0621-\u064A\s]', ' ', text)
    text = re.sub(r'(.)\1+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = remove_stopwords(text)
    
    return text


def main():
    print("⏳ جاري قراءة ملف البيانات الفعلي...")
    try:
        df = pd.read_csv("arabic_news_small.csv")
    except FileNotFoundError:
        print("❌ خطأ: ملف 'arabic_news_small.csv' غير موجود في نفس الفولدر!")
        return

    df = df.dropna(subset=['text'])
    
    df.drop_duplicates(inplace=True)
    
    print("🧹 جاري تنظيف النصوص وتطبيق المعالجة (Preprocessing)...")
    df['clean_text'] = df['text'].apply(clean_text_final)
    
    print("📋 عرض عينة من البيانات المنظفة:")
    print(df[['text', 'clean_text']].head())
    
    df.to_csv("cleaned4_news.csv", index=False)
    print("✅ تم حفظ الملف بنجاح باسم: cleaned4_news.csv")


if __name__ == "__main__":
    main()