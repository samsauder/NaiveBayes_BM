from preprocess import preprocess
from training import populate


# Asserting functionality of preprocess(filename)
def preprocess_test():
    rel_path = 'resources/dataset/BMtest.txt'

    tags_expected = ['lush', 'nature', 'mellow', 'melancholic', 'lo-fi', 'acoustic', 'surreal']

    tags = preprocess(rel_path)
    print(f"\n{tags}")
    assert tags == tags_expected  # assert that the tags extracted match the expected tags
    print(f"\nSUCCESS | test tag-list extracted")
    return tags


# Asserting functionality of train(p_docs, n_docs)
def train_test():
    return None


# Assert that populate(p_docs_init, n_docs_init, n, ratio) outputs two lists with pos/neg ratios matching the initial ratio
def populate_test():
    p_docs_init = ['a', 'b', 'c', 'd', 'e', 'f']
    n_docs_init = ['g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't']
    ratio = len(p_docs_init) / (len(p_docs_init) + len(n_docs_init))  # 0.3 positive-negative ratio
    n = 10  # desired combined length of the two output lists

    p_docs, n_docs = populate(p_docs_init, n_docs_init, n, ratio)

    plen_expected = round(ratio * n)      # expected length of p_docs
    nlen_expected = round((1-ratio) * n)  # expected length of n_docs

    print(f"\nplen expected |  {plen_expected}")
    print(f"nlen expected |  {nlen_expected}\n")

    print(f"plen actual   |  {len(p_docs)}")
    print(f"nlen actual   |  {len(n_docs)}\n")

    print(f"p_docs        |  {p_docs}")
    print(f"n_docs        |  {n_docs}")

    # TASK   round plen_expected and nlen_expected according to populate implementation
    assert ((len(p_docs) == plen_expected) and
            (len(n_docs) == nlen_expected))  # assert that the output lists are correctly sized

    print(f"\nSUCCESS | output lists have expected lengths")


# preprocess_test()
populate_test()
