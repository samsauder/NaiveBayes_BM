# Returns a sorted dictionary of each album in the dataset and its associated net lambda score

from helpers import dsort
from predict import score


# INPUT: albums dictionary of album_name and album_taglists {"name" : [ [] .. [] ]}, lambda table, logprior
# Output: a list of album names and their lambda scores (descending sort)
def favorite(albums, lambdas, logprior):
    scored_albums = dict()

    for name in albums.keys():  # for each album
        tags = albums[name]  # list of tags for the specified album

        l = score(tags, lambdas, logprior)  # lambda score
        scored_albums[name] = l  # add the album name and its score as an entry in scored_albums

        # avg_lambda = score(tags, lambdas, logprior) / len(tags)  # net lambda score divided by number of tags
        # scored_albums[name] = avg_lambda  # add the album name and its score as an entry in scored_albums

    scored_albums_dsc = dsort(scored_albums)  # scored albums sorted in descending score order

    return scored_albums_dsc










