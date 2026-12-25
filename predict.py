# Predict pos/neg from a list of tags
from colorama import Fore


# Input: a list of tags, the lambdas dictionary, the logprior (from training)
# Output: a result boolean: True if positive_good+, False if negative_mid-
def predict(taglist, lambdas, logprior, threshold, verbose_mode):
    sum = score(taglist, lambdas, logprior)

    if verbose_mode:
        color = Fore.LIGHTBLUE_EX if sum > threshold else Fore.LIGHTRED_EX
        print(f" λ:           {color}{round(sum, 2)}{Fore.RESET}")

    return sum > threshold  # return True if net lambda score is greater than threshold


# Input: a list of tags, the lambdas dictionary, the logprior (from training)
# Output: a lambda score: may be positive_good+, zero, or negative_mid-
def score(taglist, lambdas, logprior):
    sum = 0
    for tag in taglist:
        if tag in lambdas.keys():  # if tag is in the vocabulary
            sum += lambdas[tag]  # add the lambda score of the current tag to sum

    sum += logprior

    return sum
