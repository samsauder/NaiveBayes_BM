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

    ## lambdas, logprior = train(p_docs, n_docs)

    ## print("\n")
    ## print("{:<30} {:<30}".format("TAG", "LAMBDA"))
    ## print("----------------------------------------")
    ## as_table(lambdas)
    # ================================================================================================================
    # Predict class for a new list of tags

    ##rel_path = 'resources/dataset/BMtest3.txt'

    ## taglist = preprocess(rel_path)                # get taglist from file
    ## result = predict(taglist, lambdas, logprior)  # predict result

    ## print(f"Like? |  {result}")

    # ================================================================================================================

    accuracy = kfold(p_docs, n_docs, 4)
    print(f"\n\n(AVERAGE ACCURACY | {round(accuracy, 2)})")




main()

# ------------------------------------------------------------------------------------------------------------------
