from helpers import as_table
from predict import predict
from preprocess import preprocess
from training import train, kfold


# Returns a list of filenames from a start index to an end index (both inclusive) in /resources/dataset/
def gen_filenames(start_i, end_i, path, prefix, extension):
    return ["".join([path, prefix, str(num), extension]) for num in list(range(start_i, end_i + 1))]


def main():
    print("NaiveBayes_BM")

    neg_i = 10  # the index at which the negative documents begin (so that the dataset's labels can be modified later)

    p_docs = gen_filenames(0, neg_i - 1, "resources/dataset/", 'BM', '.txt')   # positive docs
    n_docs = gen_filenames(neg_i, 31, "resources/dataset/", 'BM', '.txt')  # negative docs

    lambdas, logprior = train(p_docs, n_docs)

    print("\n")
    print("{:<30} {:<30}".format("TAG", "LAMBDA"))
    print("----------------------------------------")
    as_table(lambdas)

    # ================================================================================================================
    # Predict class for a new list of tags
    print("===========================================================================================================")
    rel_path = 'resources/dataset/BMtest3.txt'

    print(f"Classifying {rel_path[18:]}\n")
    print("----------------------------------------")

    taglist = preprocess(rel_path)  # get taglist from file
    print(f"{taglist}")

    result = predict(taglist, lambdas, logprior)  # predict result

    print(f"Like? |  {result}")
    print("===========================================================================================================")
    ## return # stop before computing accuracy
    # ================================================================================================================

    # print(f"\nbestk={bestk(p_docs, n_docs)}")
    k = 10  # number of folds
    accuracy = kfold(p_docs, n_docs, k)  # best (up to 10): 10
    print(f"\n\n[ AVERAGE ACCURACY    {round(accuracy, 2)} ]    w/  Stratified {k}-fold Validation")


def bestk(p_docs, n_docs):
    best = -1
    best_i = -1

    for i in range(2, 11): # from 2 to 29 (inclusive)
        accuracy = kfold(p_docs, n_docs, i)
        if accuracy > best:
            best = accuracy
            best_i = i

    return best_i

main()

# ------------------------------------------------------------------------------------------------------------------
