from util import *

import math
import numpy as np

from collections import defaultdict, Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from nltk.metrics.distance import edit_distance


class InformationRetrieval():

	def __init__(self):

		self.index = None
		self.docIDs = None

		# stores term frequencies
		self.doc_term_freqs = None

		self.doc_lengths = None
		self.avg_doc_length = None

		# stores document frequencies
		self.doc_freqs = None

		self.N = 0

		# bm25 parameters
		self.k1 = 1.5
		self.b = 0.75

		# lsa variables
		self.vectorizer = None
		self.svd = None

		self.doc_lsa_vectors = None

		# number of latent topics
		self.num_topics = 200

		# weight used for hybrid scoring
		self.alpha = 0.5

		self.vocabulary = set()


	def buildIndex(self, docs, docIDs):

		self.docIDs = docIDs
		self.N = len(docs)

		# inverted index term -> docs
		inverted_index = defaultdict(list)

		doc_term_freqs = []
		doc_lengths = []
		doc_freqs = defaultdict(int)

		raw_documents = []

		for i, doc in enumerate(docs):

			words = []

			# flattening document sentences
			for sentence in doc:
				words.extend(sentence)

			words = [word.lower() for word in words]

			self.vocabulary.update(words)

			raw_text = " ".join(words)
			raw_documents.append(raw_text)

			doc_length = len(words)
			doc_lengths.append(doc_length)

			# counting term frequency
			tf = Counter(words)

			doc_term_freqs.append(tf)

			# calculating document frequency
			for term in tf.keys():
				doc_freqs[term] += 1

			# building inverted index
			for term in tf.keys():
				inverted_index[term].append(i)

		self.avg_doc_length = (
			sum(doc_lengths) / len(doc_lengths)
		)

		self.index = inverted_index
		self.doc_term_freqs = doc_term_freqs
		self.doc_lengths = doc_lengths
		self.doc_freqs = doc_freqs

		# converts docs into tfidf vectors
		self.vectorizer = TfidfVectorizer()

		tfidf_matrix = self.vectorizer.fit_transform(
			raw_documents
		)

		# reducing dimensions using svd
		self.svd = TruncatedSVD(
			n_components=self.num_topics,
			random_state=42
		)

		doc_lsa = self.svd.fit_transform(
			tfidf_matrix
		)

		# normalize vectors for cosine similarity
		self.doc_lsa_vectors = normalize(
			doc_lsa
		)


	def correctSpelling(self, word):

		# return directly if word exist
		if word in self.vocabulary:
			return word

		best_word = word
		best_distance = float("inf")

		word_length = len(word)

		# allowed edit distance
		if word_length <= 4:
			max_distance = 1

		elif word_length <= 8:
			max_distance = 2

		else:
			max_distance = 3

		for candidate in self.vocabulary:

			# skip unlikely candidates
			if abs(len(candidate) - word_length) > 2:
				continue

			if candidate[0] != word[0]:
				continue

			# levenshtein distance
			distance = edit_distance(
				word,
				candidate
			)

			if distance < best_distance:

				best_distance = distance
				best_word = candidate

		if best_distance <= max_distance:
			return best_word

		return word


	def processQuery(self, query_terms):

		corrected_terms = []

		for term in query_terms:

			term = term.lower()

			# correcting spelling
			corrected = self.correctSpelling(
				term
			)

			corrected_terms.append(corrected)

		return corrected_terms


	def bm25Scores(self, query_terms):

		scores = defaultdict(float)

		for term in query_terms:

			# skip missing terms
			if term not in self.index:
				continue

			df = self.doc_freqs[term]

			# bm25 idf formula
			idf = math.log(((self.N - df + 0.5) /(df + 0.5)) + 1
			)

			for doc_idx in self.index[term]:

				tf = self.doc_term_freqs[doc_idx][term]

				doc_length = self.doc_lengths[doc_idx]

				numerator = tf * (self.k1 + 1)

				denominator = (tf + self.k1 * (1 - self.b +self.b * (doc_length /self.avg_doc_length))
				)

				# final bm25 score
				score = idf * (
					numerator / denominator
				)

				scores[doc_idx] += score

		return scores


	def lsaScores(self, query_terms):

		query_text = " ".join(query_terms)

		# query -> tfidf vector
		query_tfidf = self.vectorizer.transform([query_text])

		# project query into latent topic space
		query_lsa = self.svd.transform(query_tfidf)

		query_lsa = normalize(query_lsa)

		# cosine similarity
		scores = np.dot(
			self.doc_lsa_vectors,
			query_lsa.T
		).flatten()

		return scores


	def normalizeScores(self, scores_dict):

		if len(scores_dict) == 0:
			return {}

		values = list(scores_dict.values())

		min_score = min(values)
		max_score = max(values)

		# avoid divide by zero
		if max_score == min_score:

			return {
				doc: 0.0
				for doc in scores_dict
			}

		normalized = {}

		for doc, score in scores_dict.items():

			# min max normalization
			normalized[doc] = ((score - min_score) / (max_score - min_score))

		return normalized


	def rank(self, queries):

		doc_IDs_ordered = []

		for query in queries:

			query_terms = []

			# flatten query
			for sentence in query:
				query_terms.extend(sentence)

			query_terms = self.processQuery(
				query_terms
			)

			# bm25 scoring
			bm25_scores = self.bm25Scores(
				query_terms
			)

			bm25_scores = self.normalizeScores(
				bm25_scores
			)

			# lsa similarity scoring
			lsa_scores_array = self.lsaScores(
				query_terms
			)

			lsa_scores = {}

			for doc_idx in range(self.N):

				lsa_scores[doc_idx] = float(lsa_scores_array[doc_idx])

			lsa_scores = self.normalizeScores(
				lsa_scores
			)

			final_scores = {}

			for doc_idx in range(self.N):

				bm25_score = bm25_scores.get(
					doc_idx,
					0.0
				)

				lsa_score = lsa_scores.get(
					doc_idx,
					0.0
				)

				# combining bm25 + lsa
				final_score = (
					self.alpha * bm25_score +
					(1 - self.alpha) * lsa_score
				)

				final_scores[doc_idx] = final_score

			# sorting docs by score
			ranked_docs = sorted(
				final_scores.items(),
				key=lambda x: x[1],
				reverse=True
			)

			ranked_doc_ids = [
				self.docIDs[doc_idx]
				for doc_idx, score in ranked_docs
			]

			doc_IDs_ordered.append(ranked_doc_ids)

		return doc_IDs_ordered