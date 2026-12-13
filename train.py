#


# Input  |  a set of positive tag-list and a set of negative tag-list files
# Output |  lambda table and a logprior
def train(docs_pos, docs_neg):
    print("Training model...")
    lambda_table = None  # table of log likelihoods for each word
    logprior = None      # log ratio of pos to neg words

    # 1. preprocess (tokenize a comma separated list of tags)
    # 2. compute frequency table
    # 3. compute conditional probability table
    # 4. compute lambda table
    # 5. compute the logprior

    return lambda_table, logprior


# [HELPERS] =====================================================================================================

# Input  | filename for a certain album tag-list (from resources/dataset)
# Output | a list of its tags
def preprocess(filename):
    tags = []

    with open(filename, 'r') as file:
        for line in file:
            if not (line[0] == "#" or line.strip() == ""):  # if line is neither blank nor a comment
                tags.extend(line.split(", "))  # tokenize tag-list in file

    return tags


