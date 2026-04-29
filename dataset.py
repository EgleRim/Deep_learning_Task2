"""Scrape product reviews from pigu.lt and save them in JSONL format.

This module uses cloudscraper to avoid simple anti-bot protection and extracts
review text only from product review pages. The output is intended for later
text cleaning and sentiment annotation.
"""

import json
import time
from tqdm import tqdm
import cloudscraper
from bs4 import BeautifulSoup

# Product review pages to scrape. Each URL points to a separate review page on pigu.lt.
PRODUCT_URLS = [
    "https://pigu.lt/lt/review/666341/1039724?ob=rating#reviews",  # kvepalai
    "https://pigu.lt/lt/review/105734177/129235542#review-10",     # dulkiu siurblys
    "https://pigu.lt/lt/review/11863653/13403873?ob=worst#reviews", # gyvatvoriu zirkles
    "https://pigu.lt/lt/review/25819545/24856510#review-10",     # metalo detektorius
    "https://pigu.lt/lt/review/43147103/48907868?ob=rating#reviews", # daroviu pjaustykle
    "https://pigu.lt/lt/review/11331154/12903394?ob=worst&type=pagination#reviews", # aliejaus purskiklis
    "https://pigu.lt/lt/review/26877800/26209290?ob=worst#reviews", # stevija tabletes
    "https://pigu.lt/lt/review/37850768/41186213?ob=worst#reviews", # kava
    "https://pigu.lt/lt/review/44079083/50033988?ob=worst#reviews", # telefonas
    "https://pigu.lt/lt/review/25941475/25164615?ob=worst#reviews", # pagalve
    "https://pigu.lt/lt/review/62659613/77347743?ob=worst#reviews", # draskykle katems
    "https://pigu.lt/lt/review/5343865/8297875?ob=worst#reviews", # radijas
    "https://pigu.lt/lt/review/5290459/8197717?ob=worst#reviews", # dziovykle
    "https://pigu.lt/lt/review/49042569/57429549?ob=worst#reviews", # vakuminiai maisai
]
OUTPUT_FILE = "pigu_reviews.jsonl"

def get_soup(url):
    """Fetch HTML content for a URL and parse it with BeautifulSoup."""
    scraper = cloudscraper.create_scraper()
    response = scraper.get(url)
    return BeautifulSoup(response.content, "html.parser")


def extract_reviews(soup):
    """Extract review text blocks from the parsed page HTML."""
    reviews = []
    seen_texts = set()  # to deduplicate

    reviews_container = soup.find("div", class_="c-reviews")
    print(f"Reviews container found: {reviews_container is not None}")
    if not reviews_container:
        return reviews

    # Identify blocks that likely contain full review paragraphs.
    all_divs = reviews_container.find_all("div")
    review_blocks = [
        div for div in all_divs
        if div.find("p") and len(div.get_text(strip=True)) > 50
    ]
    print(f"Review blocks found: {len(review_blocks)}")

    for block in review_blocks:
        p_tags = block.find_all("p")
        for p in p_tags:
            p_text = p.get_text(strip=True)
            if (len(p_text) > 20
                and "pardavėjas" not in p_text.lower()
                and "informacija" not in p_text.lower()
                and not p_text.startswith("(")
                and "įvertinimai" not in p_text
                and "gali įvertinti" not in p_text
                and "rekomenduoja" not in p_text
                and p_text not in seen_texts):
                reviews.append({
                    "source": "pigu",
                    "text": p_text
                })
                seen_texts.add(p_text)
                break

    return reviews


def scrape_product_reviews(start_url, max_pages=1):
    """Scrape the specified product review page and return all extracted reviews."""
    url = start_url
    all_reviews = []

    for _ in tqdm(range(max_pages)):
        soup = get_soup(url)
        if not soup:
            break

        reviews = extract_reviews(soup)
        all_reviews.extend(reviews)

        time.sleep(2)  # polite delay

    return all_reviews


def save_to_jsonl(data, filename):
    """Write a list of dictionaries as newline-delimited JSON."""
    with open(filename, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    """Main entry point for scraping all configured product URLs."""
    all_reviews = []

    for url in PRODUCT_URLS:
        page_reviews = scrape_product_reviews(url, max_pages=1)
        print(f"Collected {len(page_reviews)} reviews from {url}")
        all_reviews.extend(page_reviews)

    print(f"Collected {len(all_reviews)} total reviews")

    save_to_jsonl(all_reviews, OUTPUT_FILE)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()