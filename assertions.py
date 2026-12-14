from preprocess import preprocess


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



preprocess_test()
