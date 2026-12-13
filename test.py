from train import preprocess


def preprocess_test():
    rel_path = 'resources/dataset/BMtest.txt'

    tags_expected = ['lush', 'nature', 'mellow', 'melancholic', 'lo-fi', 'acoustic', 'surreal']

    tags = preprocess(rel_path)
    print(f"\n{tags}")
    assert tags == tags_expected  # assert that the tags extracted match the expected tags
    print(f"\nSUCCESS | test tag-list extracted")

preprocess_test()
