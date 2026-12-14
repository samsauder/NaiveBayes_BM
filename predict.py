


# Input: a list of tags, the lambdas dictionary, the logprior (from training)
# Output: a result boolean: True if positive, False if negative
def predict(taglist, lambdas, logprior):
    sum = 0
    for tag in taglist:
        if tag in lambdas.keys():  # if tag is in the vocabulary
            sum += lambdas[tag]  # add the lambda score of the current tag to sum

    sum += logprior

    print(f"\nNet Lambda | {round(sum, 2)}")

    return sum > 0  # return True if net lambda score is greater than 0


