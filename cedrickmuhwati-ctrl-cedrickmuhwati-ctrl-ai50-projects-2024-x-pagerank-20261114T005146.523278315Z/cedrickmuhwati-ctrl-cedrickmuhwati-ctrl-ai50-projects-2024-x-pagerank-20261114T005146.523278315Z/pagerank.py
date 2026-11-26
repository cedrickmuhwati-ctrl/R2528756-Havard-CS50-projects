import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    distribution = dict()
    num_pages = len(corpus)
    links = corpus[page]

    # If page has no outgoing links, interpret it as having links to all pages
    if not links:
        for p in corpus:
            distribution[p] = 1 / num_pages
        return distribution

    # Base probability from damping factor and random choice across all pages
    base_prob = (1 - damping_factor) / num_pages
    for p in corpus:
        distribution[p] = base_prob

    # Additional probability from links
    link_prob = damping_factor / len(links)
    for p in links:
        distribution[p] += link_prob

    return distribution
    raise NotImplementedError


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    counts = {page: 0 for page in corpus}
    
    # Choose first sample at random
    current_page = random.choice(list(corpus.keys()))
    counts[current_page] += 1

    for _ in range(1, n):
        model = transition_model(corpus, current_page, damping_factor)
        pages = list(model.keys())
        probabilities = list(model.values())
        
        # Choose next sample based on transition model probabilities
        current_page = random.choices(pages, weights=probabilities, k=1)[0]
        counts[current_page] += 1

    # Convert counts to proportions
    pagerank = {page: count / n for page, count in counts.items()}
    return pagerank
    raise NotImplementedError


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    until values converge within 0.001.
    """
    num_pages = len(corpus)
    # Start by assigning each page a rank of 1 / N
    pagerank = {page: 1 / num_pages for page in corpus}
    
    # Handle pages with no links by treating them as linking to all pages
    modified_corpus = dict()
    for page in corpus:
        if not corpus[page]:
            modified_corpus[page] = set(corpus.keys())
        else:
            modified_corpus[page] = corpus[page]

    while True:
        new_pagerank = dict()
        max_change = 0

        for page in corpus:
            # First term: (1 - d) / N
            rank = (1 - damping_factor) / num_pages

            # Second term: sum over all pages i that link to page
            sum_prob = 0
            for i in modified_corpus:
                if page in modified_corpus[i]:
                    sum_prob += pagerank[i] / len(modified_corpus[i])

            rank += damping_factor * sum_prob
            new_pagerank[page] = rank

        # Check for convergence (change less than 0.001 for all pages)
        for page in corpus:
            change = abs(new_pagerank[page] - pagerank[page])
            if change > max_change:
                max_change = change

        pagerank = new_pagerank

        if max_change < 0.001:
            break

    return pagerank
    raise NotImplementedError


if __name__ == "__main__":
    main()
