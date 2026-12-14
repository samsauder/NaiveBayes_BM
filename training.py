from helpers import *
## from main import gen_filenames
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

# ---------------------------------------------------------------------------------------------------------------------

# Validate the model on unseen data: train and test across k subset-combos and average performance
# Input: index range of the dataset, the number of folds k
def kfold(start_i, end_i, k):

    # get master list of taglist filenames (from /resources/dataset)
    ## docs = gen_filenames(start_i, end_i, "resources/dataset/", 'BM', '.txt')  # every taglist file

    # performance = None

    for fold in range(0, k):  # successively use each individual fold as test data

        # train the model on (k-1) folds
        lambdas, logprior = train(p_docs, n_docs)

        # test the model on the remaining fold

        return



# Input:  all positive docs, all negative docs, # of folds, starting index of the test fold
# Output: two subsets of the union of the given lists of documents
# - one of size (1 / k) * len(docs)
# - one of size ((k-1) / k) * len(docs)
#
# (also ensure that the proportion of positive to negative is as close as possible to the original dataset)
def partition(p_docs, n_docs, k, fold_i):
    fold = None  # the fold portion of the union of all docs      (a tuple of positive and negative lists)
    rest = None  # the remaining portion of the union of all docs (a tuple of positive and negative lists)

    ratio = p_docs / n_docs  # initial pos/neg ratio among documents

    ## -----------------------------------------------
    # fold_size
    # rest_size

    # populate fold with fold_size number of docs (retaining initial pos/neg doc ratio)
    # populate rest with rest_size number of docs (retaining initial pos/neg doc ratio)

    ## -----------------------------------------------

    return fold, rest



# Populates two lists (summing to size n) each with positive and negative documents
#   (preserving the initial pos/neg ratio as much as possible)
def populate(p_docs_init, n_docs_init, n, ratio):
    plen_init = len(p_docs_init)
    nlen_init = len(n_docs_init)

    m = plen_init + nlen_init  # total number of initial documents
    x = n/m                    # factor to scale the total number of initial documents by

    # ------------------------------------------------------------
    # Construct the scaled down lists (retaining pos/neg ratio)
    p_end_i = round(x * plen_init)  # end index for the p_docs sublist
    n_end_i = round(x * nlen_init)  # end index for the n_docs sublist

    p_docs = p_docs_init[0:p_end_i]  # get the p_docs sublist
    n_docs = n_docs_init[0:n_end_i]  # get the n_docs sublist
    # ------------------------------------------------------------

    return p_docs, n_docs


