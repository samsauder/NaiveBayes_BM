from helpers import as_table
from train import train

# Returns a list of filenames from a start index to an end index (both inclusive) in /resources/dataset/
def gen_filenames(start_i, end_i, path, prefix, extension):
    return ["".join([path, prefix, str(num), extension]) for num in list(range(start_i, end_i))]


def main():
    print("NaiveBayes_BM")

    p_docs = gen_filenames(0, 9, "resources/dataset/", 'BM', '.txt')   # positive docs
    n_docs = gen_filenames(10, 31, "resources/dataset/", 'BM', '.txt')  # negative docs

    lambdas, logprior = train(p_docs, n_docs)

    print("\n")
    print("{:<30} {:<30}".format("TAG", "LAMBDA"))
    print("----------------------------------------")
    as_table(lambdas)

main()

# ------------------------------------------------------------------------------------------------------------------
