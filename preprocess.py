

# Input  | filename for a certain album tag-list (from resources/dataset)
# Output | a list of its tags
def preprocess(filename):
    tags = []

    with open(filename, 'r') as file:
        for line in file:
            if not (line[0] == "#" or line.strip() == ""):  # if line is neither blank nor a comment
                line_tags = line.split(", ")
                tags.extend(line_tags)  # tokenize tag-list in file

    return tags