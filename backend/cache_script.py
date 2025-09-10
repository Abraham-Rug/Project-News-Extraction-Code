from transformers import pipeline
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

# Download and cache embedding model
# SentenceTransformer("all-MiniLM-L6-v2")

# Download and cache sentiment model
pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
#
# Download and cache zero-shot classification model
pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Downloads and caches the embedding model
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Downloads and caches the sentiment model
AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

# Downloads and caches the zero-shot classification model
AutoModelForSequenceClassification.from_pretrained("facebook/bart-large-mnli")
AutoTokenizer.from_pretrained("facebook/bart-large-mnli")