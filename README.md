# NaiveBayes_BM

**NaiveBayes_BM** is a model that predicts whether the user will **like** or **not-like** a specific music album by its list of associated tags. I source tag data for 32 *Black Metal* albums I have listened to and manually evaluated (31% of which I **like**) from the *rateyourmusic* online music database (metadata on 7M+ music releases).

The program applies the Naïve Bayes classifier to album tag data from one of the Internet's largest music databases.
+ splits up the training data (album tag-lists) into **like** and **not-like** groups
+ trains the model on the two groups of annotated album tag-list data, calculating a log likelihood **λ** table covering all possible unique tags
+ computes accuracy: finds the percentage of cases that the model correctly classifies new album tag-list data into **like** and **dislike**
