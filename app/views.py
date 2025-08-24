from django.views.generic import TemplateView,ListView
from django.views.generic.edit import CreateView
from .forms import PostForm
from .models import Post
from django.urls import reverse_lazy
import requests
from uuid import uuid4
from janome.tokenizer import Tokenizer
from nltk.corpus import wordnet
import requests
from sentence_transformers import SentenceTransformer, util
import nltk
from itertools import product
import markdown
from django.conf import settings 
import os
from dotenv import load_dotenv


load_dotenv(os.path.join(settings.BASE_DIR, ".env"))

def ensure_nltk_data():
    try:
        nltk.data.find('corpora/wordnet')
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        nltk.download('wordnet')
        nltk.download('omw-1.4')
# サーバー起動時に1回だけ実行
ensure_nltk_data()


# --- 形態素解析 ---
def tokenize(text):
    tokenizer = Tokenizer()
    return [t.surface for t in tokenizer.tokenize(text)]

# --- 類義語取得 ---
def get_synonyms(word, top_n=2):
    synonyms = set()
    synsets = wordnet.synsets(word, lang="jpn")
    for syn in synsets:
        for lemma in syn.lemmas(lang="jpn"):
            if lemma.name() != word:
                synonyms.add(lemma.name())
    return list(sorted(synonyms))[:top_n]

# --- 検索クエリ展開 ---
def expand_queries(text):
    tokens = tokenize(text)
    expanded_tokens = []
    for token in tokens:
        syns = get_synonyms(token)
        if syns:
            expanded_tokens.append([token] + syns)
        else:
            expanded_tokens.append([token])
    queries = [' '.join(p) for p in product(*expanded_tokens)]
    return queries

# --- Qiita API ---
QIITA_TOKEN = os.getenv("QIITA_TOKEN")
QIITA_URL = "https://qiita.com/api/v2/items"
HEADERS = {"Authorization": f"Bearer {QIITA_TOKEN}"}

def get_data(url, headers, count, title=None):
    if title:
        params = {"page": 1, "per_page": count, "query": f"title:{title}"}
    else:
        params = {"page": 1, "per_page": count}
    res = requests.get(url, params=params, headers=headers)
    res.raise_for_status()
    return res.json()

def get_qiita_titles(user_input, top_n=3):
    queries = expand_queries(user_input)

    all_titles = []
    for q in queries:
        data = get_data(QIITA_URL, HEADERS, 100, title=q)
        for item in data:
            all_titles.append(item["title"])

    if not all_titles:
        return ""

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query_emb = model.encode(user_input, convert_to_tensor=True)
    cand_embs = model.encode(all_titles, convert_to_tensor=True)
    similarities = util.cos_sim(query_emb, cand_embs)[0]

    results = sorted(zip(all_titles, similarities.tolist()), key=lambda x: x[1], reverse=True)
    top_titles = [title for title, _ in results[:top_n]]
    return " ".join(top_titles)



class Create(CreateView):
    model = Post
    form_class = PostForm
    template_name = "create.html"
    success_url = reverse_lazy("list")

    def form_valid(self, form):
        user_input = form.cleaned_data['input']

        # --- Qiita記事取得 ---
        queries = expand_queries(user_input)
        all_items = []
        for q in queries:
            data = get_data(QIITA_URL, HEADERS, 100, title=q)
            all_items.extend(data)

        # 上位3件を選択（タイトルでソート、必要なら類似度スコアで変更可）
        top_items = sorted(
            [(item["title"], item) for item in all_items],
            key=lambda x: x[0]
        )[:3]

        # ドキュメントまとめ
        combined_content = ""
        output_title = []
        output_body = []
        output_url = []

        for title, item in top_items:
            body = item.get("body", "")
            url_article = item.get("url", "")
            combined_content += f"### {title}\n{body}\n\n"
            output_title.append(title)
            output_body.append(body)
            output_url.append(url_article)

        # --- Gemini API呼び出し ---
        api_key = os.getenv("GEMINI_API_KEY")
        url_gemini = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
        headers = {"Content-Type": "application/json", "X-goog-api-key": api_key}
        data = {
            "contents": [
                {"parts": [{"text": f"次の内容をまとめて、かつ、より分かりやすくできるところや間違っているところは補足して、以下のtitleに即した、わかりやすいブログ記事風にしてください。:\n\ntitle:{output_title[0]}\n{combined_content}"}]}
            ]
        }

        response = requests.post(url_gemini, headers=headers, json=data).json()
        try:
            api_title = response['candidates'][0]['content']['parts'][0]['text']
        except (KeyError, IndexError):
            api_title = "生成に失敗しました。"

        html_output = markdown.markdown(api_title)

        # --- DB保存 ---
        form.instance.input = user_input
        form.instance.output = html_output      # Gemini生成結果
        form.instance.output_title = output_title # JSONField
        form.instance.output_url = output_url

        # セッションID
        if not self.request.session.get('session_id'):
            self.request.session['session_id'] = str(uuid4())
        form.instance.session_id = self.request.session['session_id']

        self.object = form.save()
        self.request.session['latest_post_id'] = self.object.id

        return super().form_valid(form)


class List(ListView):
    model = Post
    template_name = "list.html"
    context_object_name = "posts"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        latest_id = self.request.session.get('latest_post_id')
        if latest_id:
            context['latest_post'] = Post.objects.filter(id=latest_id).first()
        else:
            context['latest_post'] = None
        return context