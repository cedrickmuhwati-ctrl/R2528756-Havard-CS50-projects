import nltk
import sys

TERMINALS = """
Adj -> "active" | "saved" | "bed" | "blue" | "comfortable" | "curious" | "dark" | "difficult" | "dry" | "empty" | "fast" | "good" | "little" | "modern" | "old" | "ordinary" | "neat" | "quiet" | "red" | "small" | "smart" | "slow" | "soft" | "tall" | "warm" | "wet" | "white" | "yellow"
Adv -> "abruptly" | "always" | "clearly" | "clearly" | "continually" | "furiously" | "gently" | "periodically" | "quicker" | "rapidly" | "slowly" | "suddenly" | "twice"
Conj -> "and" | "but" | "or"
Det -> "a" | "an" | "every" | "his" | "my" | "the" | "their" | "this"
N -> "action" | "activity" | "area" | "armchair" | "battery" | "beach" | "bear" | "boy" | "brother" | "car" | "cat" | "chair" | "child" | "class" | "clerk" | "corner" | "country" | "day" | "desk" | "diamond" | "door" | "energy" | "experiment" | "family" | "field" | "friend" | "girl" | "holiday" | "home" | "horse" | "hospital" | "house" | "idea" | "key" | "king" | "library" | "light" | "lion" | "man" | "memory" | "message" | "morning" | "mountain" | "name" | "night" | "notebook" | "object" | "painter" | "painting" | "paint" | "pen" | "pencils" | "person" | "picture" | "piece" | "plane" | "plant" | "project" | "quest" | "question" | "rain" | "reading" | "room" | "safari" | "sailing" | "sea" | "shoe" | "sister" | "station" | "stop" | "story" | "sun" | "system" | "table" | "tea" | "teacher" | "telephone" | "term" | "test" | "time" | "train" | "tree" | "trip" | "uncle" | "visit" | "writer" | "year" | "holmes" | "she" | "he" | "it" | "they" | "i" | "you"
P -> "about" | "above" | "across" | "after" | "along" | "around" | "at" | "before" | "behind" | "below" | "beside" | "between" | "during" | "for" | "from" | "in" | "into" | "near" | "of" | "on" | "out" | "over" | "past" | "through" | "to" | "toward" | "under" | "up" | "with"
V -> "arrived" | "came" | "chuckled" | "chunked" | "chucked" | "clapped" | "coaxed" | "deduced" | "did" | "examined" | "excused" | "exercised" | "explored" | "found" | "got" | "had" | "imagined" | "implied" | "kept" | "looked" | "missed" | "needed" | "objected" | "observed" | "played" | "preferred" | "proved" | "produced" | "realized" | "reasoned" | "resulted" | "sat" | "saw" | "said" | "selected" | "started" | "stopped" | "studied" | "tasted" | "told" | "took" | "thought" | "traced" | "walked" | "wanted" | "was" | "went" | "whispered" | "whistled" | "worked"
"""

# Context-free grammar rules for NONTERMINALS
NONTERMINALS = """
S -> NP VP | S Conj S
NP -> N | Det N | Det AP N | AP N | NP PP
AP -> Adj | Adj AP
VP -> V | V NP | V PP | VP Adv | Adv VP
PP -> P NP
"""

grammar = nltk.CFG.fromstring(NONTERMINALS + TERMINALS)
parser = nltk.ChartParser(grammar)


def main():
    if len(sys.argv) == 2:
        with open(sys.argv[1]) as f:
            s = f.read()
    else:
        s = input("Sentence: ")

    # Convert sentence into list of words
    try:
        tokens = preprocess(s)
    except Exception as e:
        sys.exit(f"Error tokenizing sentence: {e}")

    # Attempt to parse tree
    try:
        trees = list(parser.parse(tokens))
    except ValueError as e:
        print(e)
        return
    if not trees:
        print("Could not parse sentence.")
        return

    # Print each tree with noun phrase chunks
    for tree in trees:
        tree.pretty_print()

        print("Noun Phrase Chunks")
        for np in np_chunk(tree):
            print(" ".join(np.leaves()))


def preprocess(sentence):
    """
    Convert `sentence` to a list of lowercased words.
    Exclude any word that does not contain at least one alphabetic character.
    """
    tokens = nltk.word_tokenize(sentence)
    return [word.lower() for word in tokens if any(c.isalpha() for c in word)]


def np_chunk(tree):
    """
    Return a list of all noun phrase chunks in the sentence tree.
    A noun phrase chunk is a subtree of the original tree whose label is NP 
    and that does not itself contain other noun phrases as subtrees.
    """
    chunks = []
    for subtree in tree.subtrees():
        if subtree.label() == "NP":
            has_nested_np = any(
                child.label() == "NP" 
                for child in subtree.subtrees() if child != subtree
            )
            if not has_nested_np:
                chunks.append(subtree)
    return chunks


if __name__ == "__main__":
    main()