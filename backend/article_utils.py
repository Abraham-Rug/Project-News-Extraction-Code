from newspaper import Article
import requests
import os
from flask import Flask, request, jsonify

def extract_article_text(url: str) -> dict:
    article = Article(url)
    try:
        article.download()
        article.parse()
        return {
            "title": article.title,
            "text": article.text,
            "keywords": article.keywords
        }
    except Exception as e:
        return {
            "title": "",
            "text": "",
            "keywords": [],
            "error": str(e)
        }

def fetch_articles_from_newsapi(query: str, api_key: str, num_articles=5):
    endpoint = 'https://newsapi.org/v2/everything'
    if not query.strip() or len(query) < 3:
        return jsonify({'error': 'Insufficient keywords to perform related search'}), 400
    params = {
        'q': query,
        'language': 'en',
        'sortBy': 'relevancy',
        'pageSize': num_articles,
        'apiKey': api_key
    }
    response = requests.get(endpoint, params=params)

    if response.status_code == 200:
        print("Here is the response from NewsAPI:", response.json())
        print(f"[NewsAPI Query] {query}")
        print(f"[NewsAPI Response] {response.status_code} {response.json()}")
        return response.json().get('articles', [])
    else:
        return []


"""

    url = ('https://newsapi.org/v2/everything?'
           'q=Apple&'
           'apiKey=6e0b41565b70485880bbd902ed525168')

    resp = requests.get(url)

    print(resp.json())

    res = requests.get("https://newsapi.org/v2/everything?q=bitcoin&apiKey=6e0b41565b70485880bbd902ed525168")
    print(res.json())
"""