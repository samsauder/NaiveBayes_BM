

# Input  | filename for a certain album tag-list (from resources/dataset)
# Output | a list of its tags, its album name
def preprocess(filename):
    name = None
    tags = []

    with open(filename, 'r') as file:
        name = "[N/A]"

        for line in file:
            if line[0] == "#":
                n1 = line.replace('#', '').replace('\n', '')
                name = n1.strip(" ")

            if not (line[0] == "#" or line.strip() == ""):  # if line is neither blank nor a comment
                line_tags = line.strip().split(", ")
                tags.extend(line_tags)  # tokenize tag-list in file

    return tags, name