from helpers import *
from predict import predict
from preprocess import preprocess


# Input  |  two lists of filenames: one for positive_good+ class, one for negative_mid- class
# Output |  a lambda table for each class and a logprior
def train(p_docs, n_docs):
    # 1. preprocess (tokenize a comma separated list of tags)

    p_taglists = [preprocess(doc)[0] for doc in p_docs]
    n_taglists = [preprocess(doc)[0] for doc in n_docs]

    # print(f"14.training   p_taglists={p_taglists}")

    # 2. compute frequency tables, conditional probability tables, and lambda tables
    p_freqs, n_freqs = freqs(p_taglists, n_taglists)
    p_probs, n_probs = probs(p_freqs, n_freqs)
    lambdas = lambs(p_probs, n_probs)

    # 3. compute the logprior
    logprior = np.log(len(p_docs)/len(n_docs))

    return lambdas, logprior

# ---------------------------------------------------------------------------------------------------------------------

# Validate the model on unseen data: train and test across k subset-combos and average performance
# Input: positive_good+ documents, negative_mid- documents, the number of folds k
def kfold(p_docs_init, n_docs_init, k, threshold, metric):
    print(f"Performing {k}-fold Validation...")

    performance = 0

    for fold in range(0, k):  # successively use each individual fold as test data
        p_docs, n_docs = p_docs_init[:], n_docs_init[:]  # modify a copy the original documents
        p_fold, n_fold, p_rest, n_rest = partition(p_docs, n_docs, k, fold)

        # train the model on (k-1) folds
        print(f"\n\n\nTraining Model |  Iteration {fold}")

        lambdas, logprior = train(p_rest, n_rest)

        # test the model on the remaining fold
        performance += test(p_fold, n_fold, lambdas, logprior, threshold, metric)


    return performance / k  # return averaged performance


# Calculate the number of times the model gave a correct negative_mid- prediction
def percentPredictedNegative(n_match_count, n_count):
    print("[% N]")
    return n_match_count / n_count  # num correct positive_good+ predictions / num total positive_good+ predictions


# Calculate the number of times the model gave a correct positive_good+ prediction
def percentPredictedPositive(p_match_count, p_count):
    print("[% P]")
    return p_match_count / p_count  # num correct positive_good+ predictions / num total positive_good+ predictions


# Calculate the number of time the model gave a correct position of either kind
def percentPredicted(match_count, p_count, n_count):
    print("[%]")
    return match_count / (p_count + n_count)


# Input: positive_good+ documents, negative_mid- documents (unseen)
# Output: performance of the model on the unseen data: p_fold union n_fold
def test(p_fold, n_fold, lambdas, logprior, threshold, metric):
    print("\tTesting model...")
    # turn p_fold and n_fold into p_taglists and n_taglists
    p_taglists = [preprocess(doc)[0] for doc in p_fold]  # !!
    n_taglists = [preprocess(doc)[0] for doc in n_fold]  # !!

    p_match_count = 0  # the number of times a prediction was correct
    n_match_count = 0

    for taglist in p_taglists:
        print(f"\t\t(+) ->  {taglist}")
        if predict(taglist, lambdas, logprior, threshold):  # prediction: positive_good+
            p_match_count += 1

    for taglist in n_taglists:
        print(f"\t\t(-) ->  {taglist}")
        if not predict(taglist, lambdas, logprior, threshold):  # prediction: negative_mid-
            n_match_count += 1

    metric_sym = None

    # Select the accuracy metric to test on
    if metric == "POS":
        accuracy = percentPredictedPositive(p_match_count, len(p_fold))
    elif metric == "NEG":
        accuracy = percentPredictedNegative(n_match_count, len(n_fold))
    elif metric == "ALL":
        accuracy = percentPredicted(p_match_count + n_match_count, len(p_fold), len(n_fold))
    else:  # error
        print(f"No such metric '{metric}'")
        return -1

    metric_sym = metric



    print("----------------------------------------------------------------------------------------------------")
    print(f"\t[ACCURACY] :  {round(accuracy, 2)}")

    performance = accuracy  # accuracy is used as the performance metric

    return performance


# Input:  all positive_good+ docs, all negative_mid- docs, # of folds, starting index of the test fold
# Output: two subsets of the union of the given lists of documents, and the complements of those subsets
# - one of size round( (1 / k) * m )
# - one of size round( ((k-1) / k) * m )
#
# (also ensure that the proportion of positive_good+ to negative_mid- is as close as possible to the original dataset)
def partition(p_docs, n_docs, k, fold_i):
    m = len(p_docs) + len(n_docs)  # total number of documents

    fold = None  # the fold portion of the union of all docs      (a tuple of positive_good+ and negative_mid- lists)
    rest = None  # the remaining portion of the union of all docs (a tuple of positive_good+ and negative_mid- lists)

    ratio = len(p_docs) / len(n_docs)  # initial pos/neg ratio among documents

    ## ---------------------------------------------------------------------------------------------
    fold_size = round(  (1 / k) * m  )      # number of elements in the fold

    # populate fold and rest (retaining initial pos/neg doc ratio)
    p_fold, n_fold, p_rest, n_rest = populate(p_docs, n_docs, fold_size, fold_i, k)

    ## ---------------------------------------------------------------------------------------------

    return p_fold, n_fold, p_rest, n_rest


# Populates two lists (summing to size n) each with positive_good+ and negative_mid- documents, returns these lists and their complements
#   (preserving the initial pos/neg ratio as much as possible)
# INPUTS: positive_good+ docs, negative_mid- docs, n, ratio, index to begin the fold at
def populate(p_docs_init, n_docs_init, n, fold_i, k):
    plen_init = len(p_docs_init)
    nlen_init = len(n_docs_init)

    # ------------------------------------------------------------
    pk_rat = plen_init / k  # ratio of plen_init to k
    nk_rat = nlen_init / k  # ratio of nlen_init to k

    p_start_i = round( pk_rat * fold_i )
    n_start_i = round( nk_rat * fold_i )

    p_end_i = p_start_i + round(pk_rat)
    n_end_i = n_start_i + round(nk_rat)

    # Construct the scaled down lists (retaining pos/neg ratio) for p_docs and n_docs
    p_docs = p_docs_init[p_start_i : p_end_i]  # get the p_docs sublist
    del p_docs_init[p_start_i : p_end_i]       #   delete it out of the initial list

    n_docs = n_docs_init[n_start_i : n_end_i]  # get the n_docs sublist
    del n_docs_init[n_start_i : n_end_i]       #   delete it out of the initial list

    # get the remaining docs from the initial lists of docs
    #   by this point the earlier subsets should be deleted, so p_docs_init and n_docs_init can be used for sets 2

    p_docs_2 = p_docs_init
    n_docs_2 = n_docs_init
    # ------------------------------------------------------------

    return p_docs, n_docs, p_docs_2, n_docs_2