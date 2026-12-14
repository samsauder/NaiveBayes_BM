# Return dictionary sorted in descending order
import string
from collections import Counter
import numpy as np


def dsort(dictionary):
    return dict(sorted(dictionary.items(), key=lambda item: item[1], reverse=True))  # sort by descending value


# Input: a set of taglists for each class
# Output a frequency table across all words in a certain class (and the other class)
def freqs(p_taglists, n_taglists):
    p_taglists_flat = [tag for taglist in p_taglists for tag in taglist]  # flattened p_taglists
    n_taglists_flat = [tag for taglist in n_taglists for tag in taglist]  # flattened n_taglists

    p_frequencies =   dict( (Counter(p_taglists_flat)) )  # frequencies in taglists of the opposite class
    n_frequencies =   dict( (Counter(n_taglists_flat)) )  # frequencies in taglists of the opposite class

    # add each key into p_frequencies that is only in n_frequencies (and the other way around)
    [p_frequencies.update({k:0}) for k, v in n_frequencies.items() if k not in p_frequencies.keys()]
    [n_frequencies.update({k:0}) for k, v in p_frequencies.items() if k not in n_frequencies.keys()]

    return dsort(p_frequencies), dsort(n_frequencies)  # return the sorted versions of the frequency dictionaries


# Input:  a frequency table for each class
# Output: a table of conditional probabilities for each word in a class (w/ Laplacian smoothing) for each class
def probs(p_freqs, n_freqs):
    p_probabilities = dict((k, prob_smooth(k, p_freqs)) for k, v in p_freqs.items())  # replaces freqs with con probs
    n_probabilities = dict((k, prob_smooth(k, n_freqs)) for k, v in n_freqs.items())  # replaces freqs with con probs

    return dsort(p_probabilities), dsort(n_probabilities)


# Input: a probabilities table for each class
# Output: a table of lambdas (log likelihoods) across each word in the class
def lambs(p_probs, n_probs):  # work in progress
    lambdas = dict()  # a dictionary of all unique words in the vocab and their lambda scores
    [lambdas.update( {k : score(p_probs[k], n_probs[k])} ) for k in p_probs.keys()] # compute the lambda of each word

    return dsort(lambdas)


# Computes the log likelihood of the ratio between a word's positive and negative conditional probabilities
def score(p_prob, n_prob):
    return np.log(np.float64(p_prob)/np.float64(n_prob))


# Apply Laplacian smoothing in calculating conditional probabilities for the f frequency dictionary of some class
def prob_smooth(word, freqs):
    freq_sum = sum(freqs.values())   # sum of all frequencies in the class
    unique_ct = len(freqs.values())  # number of unique words in the vocab

    probability = (freqs[word] + 1) / (freq_sum + unique_ct)  # likelihood of word given this class (smoothed)

    return probability


# Input  | filename for a certain album tag-list (from resources/dataset)
# Output | a list of its tags
def preprocess(filename):
    tags = []

    with open(filename, 'r') as file:
        for line in file:
            if not (line[0] == "#" or line.strip() == ""):  # if line is neither blank nor a comment
                line_tags = line.split(", ")
                tags.extend(line_tags)  # tokenize tag-list in file

    return tags


# Visualize a dictionary as an ASCII table
def as_table(dictionary):
    for k, v in dictionary.items():
        print("{:<30} {:<30}".format(k, round(v, 2)))