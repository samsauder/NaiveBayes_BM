import itertools
import os

from favorite import favorite
from helpers import as_table, dsort
from predict import predict
from preprocess import preprocess
from training import train, kfold
from colorama import Style

# Returns a list of filename paths from a start index to an end index (both inclusive) in /resources/dataset/
def gen_filenames(path):
    filenames = os.listdir(path)
    filenames1 = ["".join([path, filename]) for filename in filenames]
    return filenames1


def main():
    # print("NaiveBayes_BM")
    # print("=============================================================\n\n")

    # p_docs = gen_filenames("resources/dataset/positive_good+/")   # positive_good+ docs
    # p_docs = gen_filenames("resources/dataset/positive_excellent/")   # positive_excellent docs
    p_docs = gen_filenames("resources/dataset/positive_perfect/")   # positive_perfect docs
    n_docs = gen_filenames("resources/dataset/negative_mid-/")  # negative_mid- docs

    lambdas, logprior = train(p_docs, n_docs)

    # ---------------------------------------------------------------------------------------------------------------
    threshold = 8  # num that lambda scores must be above to be positive_good+
    k = 21  # best for POS: 20
    metric = "POS"
    find_best_k = False
    verbose_mode_dp = True   # individual training/testing output or not for display prediction
    verbose_mode_da = False  # individual training/testing output or not for display_accuracy

    ## table(lambdas, "TAG", "LAMBDA")  # word-lambda table

    ##
    # project_favorites(p_docs, n_docs, lambdas, logprior)
    ## display_accuracy(p_docs, n_docs, threshold, k, metric, find_best_k, verbose_mode_da)  # show the accuracy of the model with the given lambda prediction threshold

    # REPL for album prediction
    repl(lambdas, logprior)


# Read-Eval-Print loop for album predictions
def repl(lambdas, logprior):
    l = 60  # bar length
    sym = "-"
    print("\n")

    while True:
        bar("=", l)
        album_name = input("[ALBUM]    ")
        comma_separated_tags = input("[tags]     ")  # tags must be separated by commas
        tags = comma_separated_tags.strip().split(", ")  # list of tags for an albumNone
        predict_stdin(album_name, tags, lambdas, logprior, l)  # predict result for the given album

        rankings = ranked_taglist(tags, lambdas, 10, 1.0)
        print("\n")

        table(rankings, "TAG", "λ", l)

        bar("=", l)
        print("\n\n")


def bar(symbol, length):
    print(symbol * length)


# Predict the sentiment of an album through a string of its list of tags, lambdas, and logprior
def predict_stdin(album_name, tags, lambdas, logprior, barlen):
    # tags = comma_separated_tags.strip().split(", ")  # list of tags for an albumNone
    bar("-", barlen)

    print(f" album:       {album_name}")

    is_positive = predict(tags, lambdas, logprior, 0, True)  # also prints lambda value
    label = Style.BRIGHT + "POSITIVE" if is_positive else Style.DIM + "negative"

    print(f" prediction:  {label} {Style.RESET_ALL}")



# Show the ranked list of album names and their net lambda scores
def project_favorites(p_docs, n_docs, lambdas, logprior):
    print("[PROJECTED FAVORITES]\n")

    docs = p_docs + n_docs  # full list of valid filenames of the dataset
    albums = dict()  # dictionary for {name : tags} entries

    for i in range(0, len(docs)):  # for each filename
        tags, name = preprocess(docs[i])  # extract the list of tags and the name of the album
        albums[name] = tags  # add {name : tags} entry to the album dictionary

    scored_albums_dsc = favorite(albums, lambdas, logprior)  # get a table of favorite albums by lambda score
    table(scored_albums_dsc, "ALBUM", "LAMBDA (Σ)", 100)


# IN:  a list of tags for an album, a lambda table, a logprior, n (max # of rows to return)
# OUT: a ranked tag-lambda table (descending)
def ranked_taglist(tags, lambdas, n, threshold):
    # print(f"\n[TOP {n} TAGS]")

    rankings_dict = dict()

    for tag in tags:  # for each tag in tags
        tag_score = lambdas[tag]  # lookup lambda score of tag

        if tag_score < threshold:  # don't add entries with scores below threshold
            continue

        rankings_dict.update({tag : tag_score})  # add the tag-score to the rankings dictionary

    rankings_dict_desc = dsort(rankings_dict)  # sort rankings_dict in descending order
    return dict(itertools.islice(rankings_dict_desc.items(), n))  # return top



def display_accuracy(p_docs, n_docs, threshold, k, metric, find_best_k, verbose_mode):
    print("[ACCURACY]\n")
    accuracy = kfold(p_docs, n_docs, k, threshold, metric, verbose_mode)  # best (up to 10): 10


    if find_best_k:
        print(f"\nbestk={bestk(p_docs, n_docs, threshold, metric, verbose_mode)}")
    else:
        print(f"\n\n| Average ACCURACY ({metric})    {round(accuracy * 100, 2)}% |    w/  Stratified {k}-fold Validation")


# Show the lambdas table of {word : score} entries
def lambda_table(lambdas):
    print("\n")
    table(lambdas, "TAG", "LAMBDA", 100)
    print("---------------------------------------------------------------------------------------------------------")
    as_table(lambdas)


# INPUT: two strings denoting column names
def table(lambdas, col1, col2, len):
    # print("\n\n")
    print("{:<50} {:<30}".format(col1, col2))
    bar('-', len)
    as_table(lambdas)


# Show the model's prediction (+ / -) for the album specified by the supplied filename
def display_prediction(filename, lambdas, logprior, threshold, verbose_mode):
    print("===========================================================================================================")
    rel_path = 'resources/dataset/' + filename + ".txt"

    print(f"Classifying {rel_path[18:]}")
    print("-----------------------------------------------------------------------------------------------------------")

    taglist = preprocess(rel_path)[0]  # get taglist from file
    print(f"{taglist}")

    result = predict(taglist, lambdas, logprior, threshold, verbose_mode)  # predict result

    print(f"[Recommended : {result}]")
    print("===========================================================================================================")



# -----------------------------------------------------------------------------------------------------------------------
# Misc Helpers

def bestk(p_docs, n_docs, threshold, metric, verbose_mode):
    best = -1
    best_i = -1
    upper_bound = 30  # previosuly 11 (exlusive)

    for i in range(2, upper_bound): # from 2 to 29 (inclusive)
        accuracy = kfold(p_docs, n_docs, i, threshold, metric, verbose_mode)
        if accuracy > best:
            best = accuracy
            best_i = i

    return best_i

main()

# ------------------------------------------------------------------------------------------------------------------
