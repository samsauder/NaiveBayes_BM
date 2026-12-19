import os

from favorite import favorite
from helpers import as_table
from predict import predict
from preprocess import preprocess
from training import train, kfold


# Returns a list of filename paths from a start index to an end index (both inclusive) in /resources/dataset/
def gen_filenames(start_i, end_i, path, prefix, extension):
    filenames = os.listdir(path)

    # print(os.listdir(path))
    # return os.listdir(path)

    filenames1 = ["".join([path, filename]) for filename in filenames]
    # filenames = ["".join([path, prefix, str(num), extension]) for num in list(range(start_i, end_i + 1))]
    # print(f"\nfilenames1={filenames1}")
    # print(f"filenames={filenames}")
    # print(f"equal={filenames == filenames1}")

    return filenames1


def main():
    print("NaiveBayes_BM")
    print("=====================================================================\n\n")

    # p_docs = gen_filenames(0, 42, "resources/dataset/positive_good+/", '', '.txt')   # positive_good+ docs
    p_docs = gen_filenames(0, 42, "resources/dataset/positive_excellent/", '', '.txt')   # positive_excellent docs

    n_docs = gen_filenames(1, 22, "resources/dataset/negative_mid-/", 'BM', 'n.txt')  # negative_mid- docs


    lambdas, logprior = train(p_docs, n_docs)

    # ---------------------------------------------------------------------------------------------------------------
    threshold = -10  # num that lambda scores must be above to be positive_good+

    ## project_favorites(p_docs, n_docs, lambdas, logprior)
    ## table(lambdas, "TAG", "LAMBDA")  # word-lambda table
    display_prediction("/test/test", lambdas, logprior)  # classify the specified album, given lambdas and logprior
    ## display_accuracy(p_docs, n_docs, threshold, 2)  # show the accuracy of the model with the given lambda prediction threshold


# Show the ranked list of album names and their net lambda scores
def project_favorites(p_docs, n_docs, lambdas, logprior):
    print("[PROJECTED FAVORITES]\n")

    docs = p_docs + n_docs  # full list of valid filenames of the dataset
    albums = dict()  # dictionary for {name : tags} entries

    for i in range(0, len(docs)):  # for each filename
        tags, name = preprocess(docs[i])  # extract the list of tags and the name of the album
        albums[name] = tags  # add {name : tags} entry to the album dictionary

    scored_albums_dsc = favorite(albums, lambdas, logprior)  # get a table of favorite albums by lambda score
    table(scored_albums_dsc, "ALBUM", "LAMBDA (Σ)")


def display_accuracy(p_docs, n_docs, threshold, k):
    print("[ACCURACY]\n")
    metric = "POS"
    accuracy = kfold(p_docs, n_docs, k, threshold, metric)  # best (up to 10): 10

    print(f"\nbestk={bestk(p_docs, n_docs, threshold, metric)}")
    print(f"\n\n| Mean ACCURACY ({metric})   {round(accuracy * 10, 2) * 10}% |    w/  Stratified {k}-fold Validation")


# Show the lambdas table of {word : score} entries
def lambda_table(lambdas):
    print("\n")
    table(lambdas, "TAG", "LAMBDA")
    print("---------------------------------------------------------------------------------------------------------")
    as_table(lambdas)


# INPUT: two strings denoting column names
def table(lambdas, col1, col2):
    print("\n\n")
    print("{:<100} {:<30}".format(col1, col2))
    print("----------------------------------------------------------------------------------------------------------------")
    as_table(lambdas)


# Show the model's prediction (+ / -) for the album specified by the supplied filename
def display_prediction(filename, lambdas, logprior):
    print("===========================================================================================================")
    rel_path = 'resources/dataset/' + filename + ".txt"

    print(f"Classifying {rel_path[18:]}")
    print("----------------------------------------")

    taglist = preprocess(rel_path)[0]  # get taglist from file
    print(f"{taglist}")

    threshold = 0  # number that lambda score must be higher than to be a positive_good+
    result = predict(taglist, lambdas, logprior, threshold)  # predict result

    print(f"[Recommended : {result}]")
    print("===========================================================================================================")



# -----------------------------------------------------------------------------------------------------------------------
# Misc Helpers

def bestk(p_docs, n_docs, threshold, metric):
    best = -1
    best_i = -1

    for i in range(2, 11): # from 2 to 29 (inclusive)
        accuracy = kfold(p_docs, n_docs, i, threshold, metric)
        if accuracy > best:
            best = accuracy
            best_i = i

    return best_i

main()

# ------------------------------------------------------------------------------------------------------------------
