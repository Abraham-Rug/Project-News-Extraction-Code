from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from dotenv import load_dotenv

from article_utils import extract_article_text, fetch_articles_from_newsapi
from nlp_pipeline import extract_topics_from_text, analyze_sentiment, classify_bias, extract_noun_keywords

load_dotenv()
NEWSAPI_KEY = os.getenv('NEWSAPI_KEY')

app = Flask(__name__)
CORS(app)
@app.route('/')
def index():
    return "Welcome to my News API project"

@app.route('/analyze', methods=['POST'])
def analyze_article():
    data = request.get_json()
    article_url = data.get('url')
    article_text = data.get('text')
    article_title = ""
    if article_url:
        base_article = extract_article_text(article_url)['text']
        article_title = extract_article_text(article_url)['title']

    elif article_text:
        base_article = article_text
    else:
        return jsonify({'error': 'No article input provided'}), 400
    # base_article = "Pakistan"
    # NLP analysis
    topic_data = extract_topics_from_text(base_article)
    sentiment_result = analyze_sentiment(base_article)
    bias_result = classify_bias(base_article)

    keyword = topic_data["dominant_topics"][0]["Name"].split()[:3]  # Top 3 keywords
    raw_keywords = extract_noun_keywords(base_article)
    query = ' OR '.join(raw_keywords[:5]) if raw_keywords else article_title
    related_articles = fetch_articles_from_newsapi(query=query, api_key=NEWSAPI_KEY)

    # related_articles = fetch_articles_from_newsapi(query=keyword, api_key=NEWSAPI_KEY)
    print({
        'input_article': base_article,
        'topics': topic_data,
        'sentiment': sentiment_result,
        'political_bias': bias_result,
        'related_articles': related_articles
    })
    return jsonify({
        'input_article': base_article,
        'topics': topic_data,
        'sentiment': sentiment_result,
        'political_bias': bias_result,
        'related_articles': related_articles
    })

if __name__ == '__main__':
    app.run(debug=True)

'''
"text": "Former defence secretary Sir Ben Wallace said he makes \"no apology\" for stopping the reporting of a leak that revealed data about thousands of Afghans who had supported British forces. Writing in the Telegraph, Sir Ben said the decision to apply for an injunction was \"not a cover-up\". In February 2022, the details of nearly 19,000 people who had applied to move to the UK under the Afghan Relocations and Assistance Policy (Arap) were leaked. The previous government learned of the breach in August 2023 when some details were posted on Facebook. Sir Ben said that when he was informed of the error, he was \"determined that the first priority was to protect all those that might be at risk\". “Some may disagree but imagine if the Taliban had been alerted to the existence of this list. I would dread to think what would have happened,” he added. A new resettlement scheme—the Afghanistan Response Route—was set up in April 2024 for those on the leaked list, with about 4,500 Afghans arriving in the UK so far. The scheme is understood to have cost around £400 million, with a projected final cost of about £850 million. Details of the major data breach, the response, and the number of Afghans granted the right to live in the UK only came to light on Tuesday after a High Court judge ruled the gagging order should be lifted. The leak contained names, contact details, and some family information of people potentially at risk of harm from the Taliban. The daughter of an Afghan translator whose details were leaked told BBC's Newsnight that her whole family \"panicked\", expressing fear that the data could have fallen into the hands of the Taliban. Her grandmother, who remains in Afghanistan, is described as \"completely vulnerable\". Downing Street would not confirm whether the official responsible for the leak faced disciplinary action, stating they would not comment on individuals. Speaking in the Commons on Tuesday, Defence Secretary John Healey said the person involved in the leak was \"no longer doing the same job\" and offered a \"sincere apology\" on behalf of the government. Conservative leader Kemi Badenoch also apologised on behalf of her party. Former Conservative leader Sir Iain Duncan Smith said Parliament should have been informed about the leak, telling BBC's World Tonight: \"Parliament cannot be ignored for that length of time, we owe a duty to the public to at least have examined this.\""
'''