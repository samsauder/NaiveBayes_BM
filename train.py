from helpers import *
from preprocess import preprocess


# Input  |  two lists of filenames: one for positive class, one for negative class
# Output |  a lambda table for each class and a logprior
def train(p_docs, n_docs):
    print("Training model...")

    # 1. preprocess (tokenize a comma separated list of tags)
    p_taglists = [preprocess(doc) for doc in p_docs]
    n_taglists = [preprocess(doc) for doc in n_docs]

    # 2. compute frequency tables, conditional probability tables, and lambda tables
    p_freqs, n_freqs = freqs(p_taglists, n_taglists)
    p_probs, n_probs = probs(p_freqs, n_freqs)
    lambdas = lambs(p_probs, n_probs)

    # 3. compute the logprior
    logprior = np.log(len(p_docs)/len(n_docs))

    return lambdas, logprior

