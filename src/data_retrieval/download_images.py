# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Save hero portraits and item icons from the Deadlock API as .webp files
in src/web/static/images/, named by id so the website can look them up:

    heroes/<hero_id>.webp   hero card portrait
    items/<item_id>.webp    shop item icon (as shown in the in-game shop)

Example:
    uv run python src/data_retrieval/download_images.py
"""
from data_retrieval.common import ROOT_DIR, get_json, get_with_retries
from data_retrieval.download_assets import (HEROES_URL, ITEMS_URL,
                                            is_playable, of_type)

IMAGES_DIR = ROOT_DIR / "src" / "web" / "static" / "images"


def download(urls, path):
    """Save the first of urls that works. False if none of them do."""
    for url in urls:
        response = get_with_retries(url)
        if response.ok:
            path.write_bytes(response.content)
            return True
    return False


def save_images(images, folder):
    """images: (id, name, candidate urls). Files already there are skipped."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = skipped = 0
    missing = []
    for image_id, name, urls in images:
        path = folder / f"{image_id}.webp"
        if path.exists():
            skipped += 1
        elif download(urls, path):
            saved += 1
        else:
            missing.append(f"{name} ({image_id})")
    print(f"{folder.relative_to(ROOT_DIR)}: saved {saved}, "
          f"already had {skipped}, no image for {len(missing)}")
    for name in missing:
        print(f"  no image: {name}")


def candidates(record, *keys):
    """Image urls under keys, skipping empty and "panorama:" placeholders."""
    urls = [record.get(key) for key in keys]
    return [url for url in urls if url and "panorama:" not in url]


def main():
    heroes = get_json(HEROES_URL)
    items = get_json(ITEMS_URL)

    hero_images = [(hero["id"], hero["name"],
                    candidates(hero.get("images") or {},
                               "icon_hero_card_webp", "icon_image_small_webp"))
                   for hero in heroes if is_playable(hero)]
    # The shop icon is what players see; some items only have the plain one
    item_images = [(item["id"], item["name"],
                    candidates(item, "shop_image_webp", "image_webp"))
                   for item in of_type(items, "upgrade")]

    save_images(hero_images, IMAGES_DIR / "heroes")
    save_images(item_images, IMAGES_DIR / "items")


if __name__ == "__main__":
    main()
